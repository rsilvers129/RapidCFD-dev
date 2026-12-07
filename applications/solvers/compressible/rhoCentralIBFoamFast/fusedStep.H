/*---------------------------------------------------------------------------*\
  fusedStep.H - stage-2 fused time step for rhoCentralIBFoamFast (inviscid)
  (RapidCFD perf branch, 2026-12-07; plan: CHAOS docs/RAPIDCFD_PERF_PLAN.md)

  Replaces, for INVISCID runs, the per-step OpenFOAM machinery that cost ~45 ms
  of the 50 ms stage-1 step on the 16.5 M-cell reference case (~950 small
  kernels): the three solve(fvm::ddt + fvc::div) calls, U = rhoU/rho, the e/p
  kernel, the floors, both thermo.correct() calls and the bullet enforcement.

  Per step:
    1. fusedKTFluxKernel (fusedFlux.H) on internal faces; sound speed computed
       inline from psi (c = sqrt(gamma/psi)) - no rPsi/c temporaries.
    2. boundaryFluxKernel per patch: the fork's boundary-flux fix, written to
       the patch values of phi (needed by waveTransmissive BCs) and to
       concatenated boundary arrays used by the update.
    3. Courant on device: faceDelta (legacy, bit-for-bit max) or cellSum.
    4. fusedUpdateKernel per cell: deterministic gather of the face fluxes
       (owner faces +, losort neighbour faces -, boundary faces via a CSR built
       once), forward-Euler update of rho, rhoU, rhoE, counted floors, U, e,
       bullet enforcement (prescribed axisymmetric profile), T = e/Cv,
       psi = 1/(R T), p = rho/psi.
    5. Boundary values through OpenFOAM's BC objects (U, e incl. T evaluation,
       p) plus a small boundary-thermo kernel that does what hePsiThermo should:
       psi_b from the patch state (RapidCFD's hePsiThermo writes T into he on
       non-fixed-T patches - not reproduced here), then rho_b, rhoU_b, rhoE_b.

  Equivalence target vs the stage-1 path: round-off level (the fvMatrix
  diagonal solve and THE() Newton iteration are replaced by direct formulas),
  plus the outlet rho_b now uses the final p_b of the step (stage 1 used the
  lagged first p.correctBoundaryConditions()).
\*---------------------------------------------------------------------------*/

#ifndef fusedStep_H
#define fusedStep_H

#include <vector>
#include <cstring>

namespace Foam
{

// ---------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------

// atomic max for NON-NEGATIVE doubles: their bit patterns order like integers
__device__ inline void atomicMaxNonNeg(unsigned long long* addr, const double v)
{
    atomicMax(addr, __double_as_longlong(v));
}

template<int BS>
__device__ inline double blockMax(double v)
{
    __shared__ double sh[BS];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = BS/2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) sh[threadIdx.x] = fmax(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    return sh[0];
}

template<int BS>
__device__ inline double blockSum(double v)
{
    __shared__ double sh[BS];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = BS/2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}


// ---------------------------------------------------------------------------
// 1. fused-path flux kernel: KT flux (same arithmetic as fusedKTFluxKernel, sound
//    speed from the per-cell array written by the update) + faceDelta Courant
//    reduction (max of amaxSf*deltaCoeffs/magSf via a precomputed per-face factor,
//    and sum(amaxSf*deltaCoeffs) for the mean) - no separate Courant pass.
// ---------------------------------------------------------------------------
__global__ void fluxCourantKernel
(
    const scalar* __restrict__ rhoCell,
    const vec3*   __restrict__ rhoUCell,
    const scalar* __restrict__ eCell,
    const scalar* __restrict__ psiCell,
    const scalar* __restrict__ cCell,
    const label*  __restrict__ own,
    const label*  __restrict__ nei,
    const vec3*   __restrict__ Sf,
    const scalar* __restrict__ magSfArr,
    const scalar* __restrict__ deltaCoeffs,
    const scalar* __restrict__ dcOverMagSf,
    scalar* __restrict__ phiOut,
    vec3*   __restrict__ phiUpOut,
    scalar* __restrict__ phiEpOut,
    scalar* __restrict__ amaxSfOut,
    const label nFaces,
    const int isTadmor,
    const int doCourant,
    unsigned long long* __restrict__ maxRate,
    double* __restrict__ sumAdc
)
{
    const label face = blockIdx.x*blockDim.x + threadIdx.x;
    double rate = 0, adc = 0;
    if (face < nFaces)
    {
        const label o = own[face];
        const label n = nei[face];
        const scalar rho_p = rhoCell[o];
        const scalar rho_n = rhoCell[n];
        const vec3 rhoU_p = rhoUCell[o];
        const vec3 rhoU_n = rhoUCell[n];
        const scalar e_p = eCell[o];
        const scalar e_n = eCell[n];
        const scalar psi_p = psiCell[o];
        const scalar psi_n = psiCell[n];
        const scalar c_o = cCell[o];
        const scalar c_n_val = cCell[n];
        const scalar rPsi_p = scalar(1.0)/psi_p;
        const scalar rPsi_n = scalar(1.0)/psi_n;
        const scalar invRho_p = scalar(1.0)/rho_p;
        const scalar invRho_n = scalar(1.0)/rho_n;
        const scalar Ux_p = rhoU_p.x*invRho_p;
        const scalar Uy_p = rhoU_p.y*invRho_p;
        const scalar Uz_p = rhoU_p.z*invRho_p;
        const scalar Ux_n = rhoU_n.x*invRho_n;
        const scalar Uy_n = rhoU_n.y*invRho_n;
        const scalar Uz_n = rhoU_n.z*invRho_n;
        const scalar p_p = rho_p*rPsi_p;
        const scalar p_n = rho_n*rPsi_n;
        const vec3 sf = Sf[face];
        const scalar mSf = magSfArr[face];
        const scalar phiv_p = Ux_p*sf.x + Uy_p*sf.y + Uz_p*sf.z;
        const scalar phiv_n = Ux_n*sf.x + Uy_n*sf.y + Uz_n*sf.z;
        const scalar cSf_p = c_o*mSf;
        const scalar cSf_n = c_n_val*mSf;
        scalar ap = fmax(fmax(phiv_p + cSf_p, phiv_n + cSf_n), scalar(0.0));
        scalar am = fmin(fmin(phiv_p - cSf_p, phiv_n - cSf_n), scalar(0.0));
        scalar a_pos, a_neg, aSf_val;
        if (isTadmor)
        {
            scalar amaxSfLocal = fmax(ap, -am);
            aSf_val = scalar(-0.5)*amaxSfLocal;
            a_pos = scalar(0.5);
            a_neg = scalar(0.5);
        }
        else
        {
            const scalar denom = ap - am;
            a_pos = (denom > scalar(1e-30)) ? (ap/denom) : scalar(0.5);
            aSf_val = am*a_pos;
            a_neg = scalar(1.0) - a_pos;
        }
        const scalar aphiv_p = a_pos*phiv_p - aSf_val;
        const scalar aphiv_n = a_neg*phiv_n + aSf_val;
        const scalar amaxSfVal = fmax(fabs(aphiv_p), fabs(aphiv_n));
        phiOut[face] = aphiv_p*rho_p + aphiv_n*rho_n;
        const scalar pFace = a_pos*p_p + a_neg*p_n;
        vec3 phiUpVal;
        phiUpVal.x = aphiv_p*rhoU_p.x + aphiv_n*rhoU_n.x + pFace*sf.x;
        phiUpVal.y = aphiv_p*rhoU_p.y + aphiv_n*rhoU_n.y + pFace*sf.y;
        phiUpVal.z = aphiv_p*rhoU_p.z + aphiv_n*rhoU_n.z + pFace*sf.z;
        phiUpOut[face] = phiUpVal;
        const scalar magSqU_p = Ux_p*Ux_p + Uy_p*Uy_p + Uz_p*Uz_p;
        const scalar magSqU_n = Ux_n*Ux_n + Uy_n*Uy_n + Uz_n*Uz_n;
        phiEpOut[face] = aphiv_p*(rho_p*(e_p + scalar(0.5)*magSqU_p) + p_p)
                       + aphiv_n*(rho_n*(e_n + scalar(0.5)*magSqU_n) + p_n)
                       + aSf_val*(p_p - p_n);
        amaxSfOut[face] = amaxSfVal;
        if (doCourant)
        {
            rate = amaxSfVal*dcOverMagSf[face];
            adc = deltaCoeffs[face]*amaxSfVal;
        }
    }
    if (doCourant)
    {
        // warp reduction (all lanes participate; inactive faces contribute 0)
        for (int off = 16; off > 0; off >>= 1)
        {
            rate = fmax(rate, __shfl_down_sync(0xffffffff, rate, off));
            adc += __shfl_down_sync(0xffffffff, adc, off);
        }
        if ((threadIdx.x & 31) == 0)
        {
            atomicMaxNonNeg(maxRate, rate);
            atomicAdd(sumAdc, adc);
        }
    }
}

// EXPERIMENT (fluxArith float): identical loads/stores, arithmetic in FP32 - measures whether
// the FP64 kernel is compute-bound. Not for production results.
__global__ void fluxCourantKernelArithF32
(
    const scalar* __restrict__ rhoCell,
    const vec3*   __restrict__ rhoUCell,
    const scalar* __restrict__ eCell,
    const scalar* __restrict__ psiCell,
    const scalar* __restrict__ cCell,
    const label*  __restrict__ own,
    const label*  __restrict__ nei,
    const vec3*   __restrict__ Sf,
    const scalar* __restrict__ magSfArr,
    const scalar* __restrict__ deltaCoeffs,
    const scalar* __restrict__ dcOverMagSf,
    scalar* __restrict__ phiOut,
    vec3*   __restrict__ phiUpOut,
    scalar* __restrict__ phiEpOut,
    scalar* __restrict__ amaxSfOut,
    const label nFaces,
    const int isTadmor,
    const int doCourant,
    unsigned long long* __restrict__ maxRate,
    double* __restrict__ sumAdc
)
{
    const label face = blockIdx.x*blockDim.x + threadIdx.x;
    double rate = 0, adc = 0;
    if (face < nFaces)
    {
        const label o = own[face];
        const label n = nei[face];
        const float rho_p = rhoCell[o];
        const float rho_n = rhoCell[n];
        const vec3 rhoU_pd = rhoUCell[o]; const float rUx_p = rhoU_pd.x, rUy_p = rhoU_pd.y, rUz_p = rhoU_pd.z;
        const vec3 rhoU_nd = rhoUCell[n]; const float rUx_n = rhoU_nd.x, rUy_n = rhoU_nd.y, rUz_n = rhoU_nd.z;
        const float e_p = eCell[o];
        const float e_n = eCell[n];
        const float psi_p = psiCell[o];
        const float psi_n = psiCell[n];
        const float c_o = cCell[o];
        const float c_n_val = cCell[n];
        const float rPsi_p = float(1.0)/psi_p;
        const float rPsi_n = float(1.0)/psi_n;
        const float invRho_p = float(1.0)/rho_p;
        const float invRho_n = float(1.0)/rho_n;
        const float Ux_p = rUx_p*invRho_p;
        const float Uy_p = rUy_p*invRho_p;
        const float Uz_p = rUz_p*invRho_p;
        const float Ux_n = rUx_n*invRho_n;
        const float Uy_n = rUy_n*invRho_n;
        const float Uz_n = rUz_n*invRho_n;
        const float p_p = rho_p*rPsi_p;
        const float p_n = rho_n*rPsi_n;
        const vec3 sfd = Sf[face]; const float sfx = sfd.x, sfy = sfd.y, sfz = sfd.z;
        const float mSf = magSfArr[face];
        const float phiv_p = Ux_p*sfx + Uy_p*sfy + Uz_p*sfz;
        const float phiv_n = Ux_n*sfx + Uy_n*sfy + Uz_n*sfz;
        const float cSf_p = c_o*mSf;
        const float cSf_n = c_n_val*mSf;
        float ap = fmaxf(fmaxf(phiv_p + cSf_p, phiv_n + cSf_n), float(0.0));
        float am = fminf(fminf(phiv_p - cSf_p, phiv_n - cSf_n), float(0.0));
        float a_pos, a_neg, aSf_val;
        if (isTadmor)
        {
            float amaxSfLocal = fmaxf(ap, -am);
            aSf_val = float(-0.5)*amaxSfLocal;
            a_pos = float(0.5);
            a_neg = float(0.5);
        }
        else
        {
            const float denom = ap - am;
            a_pos = (denom > float(1e-30)) ? (ap/denom) : float(0.5);
            aSf_val = am*a_pos;
            a_neg = float(1.0) - a_pos;
        }
        const float aphiv_p = a_pos*phiv_p - aSf_val;
        const float aphiv_n = a_neg*phiv_n + aSf_val;
        const float amaxSfVal = fmaxf(fabsf(aphiv_p), fabsf(aphiv_n));
        phiOut[face] = aphiv_p*rho_p + aphiv_n*rho_n;
        const float pFace = a_pos*p_p + a_neg*p_n;
        float pux, puy, puz;
        pux = aphiv_p*rUx_p + aphiv_n*rUx_n + pFace*sfx;
        puy = aphiv_p*rUy_p + aphiv_n*rUy_n + pFace*sfy;
        puz = aphiv_p*rUz_p + aphiv_n*rUz_n + pFace*sfz;
        { vec3 w; w.x = pux; w.y = puy; w.z = puz; phiUpOut[face] = w; }
        const float magSqU_p = Ux_p*Ux_p + Uy_p*Uy_p + Uz_p*Uz_p;
        const float magSqU_n = Ux_n*Ux_n + Uy_n*Uy_n + Uz_n*Uz_n;
        phiEpOut[face] = aphiv_p*(rho_p*(e_p + float(0.5)*magSqU_p) + p_p)
                       + aphiv_n*(rho_n*(e_n + float(0.5)*magSqU_n) + p_n)
                       + aSf_val*(p_p - p_n);
        amaxSfOut[face] = amaxSfVal;
        if (doCourant)
        {
            rate = double(amaxSfVal)*dcOverMagSf[face];
            adc = deltaCoeffs[face]*double(amaxSfVal);
        }
    }
    if (doCourant)
    {
        // warp reduction (all lanes participate; inactive faces contribute 0)
        for (int off = 16; off > 0; off >>= 1)
        {
            rate = fmax(rate, __shfl_down_sync(0xffffffff, rate, off));
            adc += __shfl_down_sync(0xffffffff, adc, off);
        }
        if ((threadIdx.x & 31) == 0)
        {
            atomicMaxNonNeg(maxRate, rate);
            atomicAdd(sumAdc, adc);
        }
    }
}

// per-cell sound speed (initialisation; the update writes it every step afterwards)
__global__ void soundSpeedKernel
(
    const label n, const scalar* __restrict__ psi, const scalar gamma, scalar* __restrict__ c
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar rPsi = scalar(1.0)/psi[i];
    c[i] = sqrt(gamma*rPsi);            // legacy: sqrt(Cp/Cv*rPsi)
}

__global__ void dcOverMagSfKernel
(
    const label n, const scalar* __restrict__ dc, const scalar* __restrict__ magSf,
    scalar* __restrict__ out
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = dc[i]/magSf[i];
}

__global__ void halfInvVKernel(const label n, const scalar* __restrict__ V, scalar* __restrict__ out)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = scalar(0.5)/V[i];
}

// ---------------------------------------------------------------------------
// 2. boundary fluxes (one launch per patch)
// ---------------------------------------------------------------------------
__global__ void boundaryFluxKernel
(
    const label n,
    const scalar* __restrict__ rhoB,
    const vec3*   __restrict__ rhoUB,
    const vec3*   __restrict__ UB,
    const scalar* __restrict__ pB,
    const scalar* __restrict__ eB,
    const vec3*   __restrict__ SfB,
    scalar* __restrict__ phiPatch,     // phi.boundaryField()[patchi]
    scalar* __restrict__ phiCat,       // concatenated boundary arrays (offset applied)
    vec3*   __restrict__ phiUpCat,
    scalar* __restrict__ phiEpCat
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const vec3 U = UB[i];
    const vec3 sf = SfB[i];
    const scalar Un = U.x*sf.x + U.y*sf.y + U.z*sf.z;
    const scalar phiv = rhoB[i]*Un;
    phiPatch[i] = phiv;
    phiCat[i] = phiv;
    const vec3 ru = rhoUB[i];
    const scalar pb = pB[i];
    vec3 fu;
    fu.x = ru.x*Un + pb*sf.x;
    fu.y = ru.y*Un + pb*sf.y;
    fu.z = ru.z*Un + pb*sf.z;
    phiUpCat[i] = fu;
    phiEpCat[i] = (rhoB[i]*(eB[i] + scalar(0.5)*(U.x*U.x + U.y*U.y + U.z*U.z)) + pb)*Un;
}

// ---------------------------------------------------------------------------
// 3. Courant number on device
// ---------------------------------------------------------------------------
template<int BS>
__global__ void courantFaceDeltaKernel
(
    const label nIF,
    const scalar* __restrict__ amaxSf,
    const scalar* __restrict__ deltaCoeffs,
    const scalar* __restrict__ magSf,
    unsigned long long* __restrict__ maxRate,   // as double bits
    double* __restrict__ sums                    // [0] sum(amaxSf*deltaCoeffs) [1] sum(magSf)
)
{
    const label f = blockIdx.x*blockDim.x + threadIdx.x;
    double r = 0, a = 0, m = 0;
    if (f < nIF)
    {
        a = deltaCoeffs[f]*amaxSf[f];     // legacy: amaxSfbyDelta = deltaCoeffs*amaxSf
        r = a/magSf[f];                   //         max(amaxSfbyDelta/magSf)
        m = magSf[f];
    }
    const double bm = blockMax<BS>(r);
    __syncthreads();
    const double ba = blockSum<BS>(a);
    __syncthreads();
    const double bs = blockSum<BS>(m);
    if (threadIdx.x == 0)
    {
        atomicMaxNonNeg(maxRate, bm);
        atomicAdd(&sums[0], ba);
        atomicAdd(&sums[1], bs);
    }
}

template<int BS>
__global__ void courantCellSumKernel
(
    const label nCells,
    const label* __restrict__ ownStart,
    const label* __restrict__ losort,
    const label* __restrict__ losortStart,
    const scalar* __restrict__ amaxSf,
    const scalar* __restrict__ halfInvV,
    unsigned long long* __restrict__ maxRate,
    double* __restrict__ sums          // [0] sum(0.5*sum amaxSf) [1] unused (sum V precomputed)
)
{
    const label c = blockIdx.x*blockDim.x + threadIdx.x;
    double r = 0, a = 0, v = 0;
    if (c < nCells)
    {
        double s = 0;
        for (label f = ownStart[c]; f < ownStart[c+1]; ++f) s += amaxSf[f];
        for (label k = losortStart[c]; k < losortStart[c+1]; ++k) s += amaxSf[losort[k]];
        a = 0.5*s;
        r = s*halfInvV[c];
    }
    const double bm = blockMax<BS>(r);
    __syncthreads();
    const double ba = blockSum<BS>(a);
    __syncthreads();
    const double bs = blockSum<BS>(v);
    if (threadIdx.x == 0)
    {
        atomicMaxNonNeg(maxRate, bm);
        atomicAdd(&sums[0], ba);
        atomicAdd(&sums[1], bs);
    }
}

// ---------------------------------------------------------------------------
// 4. fused conservative update
// ---------------------------------------------------------------------------
struct bulletArgs
{
    const vec3* C;
    scalar* solidMask;
    scalar zNose, length, vBullet, eSolid;
    const scalar* radii;
    int nBins;
};

template<bool BULLET, bool P_FROM_NEW_PSI, bool BUDGET>
__global__ void fusedUpdateKernel
(
    const label nCells,
    const label* __restrict__ ownStart,
    const label* __restrict__ losort,
    const label* __restrict__ losortStart,
    const label* __restrict__ bStart,
    const label* __restrict__ bFace,
    const scalar* __restrict__ phi,
    const vec3*   __restrict__ phiUp,
    const scalar* __restrict__ phiEp,
    const scalar* __restrict__ phiB,
    const vec3*   __restrict__ phiUpB,
    const scalar* __restrict__ phiEpB,
    const scalar* __restrict__ V,
    const scalar dt,
    scalar* __restrict__ rho,
    vec3*   __restrict__ rhoU,
    scalar* __restrict__ rhoE,
    vec3*   __restrict__ U,
    scalar* __restrict__ e,
    scalar* __restrict__ T,
    scalar* __restrict__ psi,
    scalar* __restrict__ p,
    scalar* __restrict__ cOut,
    const scalar gamma,
    const scalar rhoMin,
    const scalar eMin,
    const scalar Cv,
    const scalar R,
    unsigned long long* __restrict__ counts,   // rho(below,nonfinite), e(below,nonfinite)
    const bulletArgs bl,
    double* __restrict__ budgetPart,           // [gridDim.x][NBQ] (budget.H), BUDGET only
    double* __restrict__ rare                  // [NRARE] every step: floor mass, bullet dP, dE
)
{
    const label c = blockIdx.x*blockDim.x + threadIdx.x;
    double bq[NBQ];
    if (BUDGET)
    {
        #pragma unroll
        for (int k = 0; k < NBQ; ++k) bq[k] = 0;
    }
    if (c < nCells)
    {

        // --- gather the flux divergence (deterministic order)
        scalar sR = 0, sE = 0;
        scalar sUx = 0, sUy = 0, sUz = 0;
        for (label f = ownStart[c]; f < ownStart[c+1]; ++f)
        {
            sR += phi[f]; sE += phiEp[f];
            const vec3 q = phiUp[f]; sUx += q.x; sUy += q.y; sUz += q.z;
        }
        for (label k = losortStart[c]; k < losortStart[c+1]; ++k)
        {
            const label f = losort[k];
            sR -= phi[f]; sE -= phiEp[f];
            const vec3 q = phiUp[f]; sUx -= q.x; sUy -= q.y; sUz -= q.z;
        }
        for (label k = bStart[c]; k < bStart[c+1]; ++k)
        {
            const label g = bFace[k];
            sR += phiB[g]; sE += phiEpB[g];
            const vec3 q = phiUpB[g]; sUx += q.x; sUy += q.y; sUz += q.z;
        }

        const scalar Vc = V[c];
        const scalar dtV = dt/Vc;
        const scalar rho0 = rho[c];
        const vec3 ru0 = rhoU[c];
        const scalar rE0 = rhoE[c];

        // --- density + counted floor (legacy: solve, then max(rho, rhoMin))
        scalar r = rho0 - dtV*sR;
        if (!isfinite(r)) { atomicAdd(&counts[1], 1ULL); r = rhoMin; }
        else if (r < rhoMin)
        {
            atomicAdd(&counts[0], 1ULL);
            if (rare) atomicAdd(&rare[0], (rhoMin - r)*Vc);
            r = rhoMin;
        }

        // --- momentum, velocity
        vec3 ru = ru0;
        ru.x -= dtV*sUx; ru.y -= dtV*sUy; ru.z -= dtV*sUz;
        vec3 u; u.x = ru.x/r; u.y = ru.y/r; u.z = ru.z/r;

        // --- total energy, internal energy + counted floor. A floored e REBUILDS rhoE
        //     (Fable round 4): the legacy solvers left rhoE alone, so the next flux - built from
        //     e - exported energy the cell did not hold; invisible to a budget that sums rhoE.
        //     The energy the floor adds is booked (rare[5]).
        scalar rE = rE0 - dtV*sE;
        const scalar ke = scalar(0.5)*(u.x*u.x + u.y*u.y + u.z*u.z);
        scalar ei = rE/r - ke;
        if (!isfinite(ei) || ei < eMin)
        {
            atomicAdd(&counts[isfinite(ei) ? 2 : 3], 1ULL);
            ei = eMin;
            const scalar rEf = r*(ei + ke);
            if (rare && isfinite(rE)) atomicAdd(&rare[5], (rEf - rE)*Vc);
            rE = rEf;
        }

        const scalar psiOld = psi[c];

        // --- immersed-boundary bullet (prescribed translation)
        if (BULLET)
        {
            const vec3 x = bl.C[c];
            const scalar s = x.z - bl.zNose;
            bool inside = false;
            if (s >= scalar(0) && s <= bl.length)
            {
                scalar fb = s/bl.length*scalar(bl.nBins - 1);
                int i0 = (int)fb;
                if (i0 < 0) i0 = 0;
                if (i0 > bl.nBins - 2) i0 = bl.nBins - 2;
                const scalar frac = fb - scalar(i0);
                const scalar Rs = bl.radii[i0]*(scalar(1) - frac) + bl.radii[i0 + 1]*frac;
                inside = (x.x*x.x + x.y*x.y <= Rs*Rs);
            }
            if (inside)
            {
                const vec3 ruPre = ru;
                const scalar rEPre = rE;
                // rho already >= rhoMin
                ei = (ei > bl.eSolid) ? ei : bl.eSolid;
                u.x = scalar(0); u.y = scalar(0); u.z = bl.vBullet;
                ru.x = scalar(0); ru.y = scalar(0); ru.z = r*bl.vBullet;
                rE = r*(ei + scalar(0.5)*bl.vBullet*bl.vBullet);
                bl.solidMask[c] = scalar(1);
                if (rare)
                {
                    atomicAdd(&rare[1], (ru.x - ruPre.x)*Vc);
                    atomicAdd(&rare[2], (ru.y - ruPre.y)*Vc);
                    atomicAdd(&rare[3], (ru.z - ruPre.z)*Vc);
                    atomicAdd(&rare[4], (rE - rEPre)*Vc);
                }
            }
            else
            {
                bl.solidMask[c] = scalar(0);
            }
        }

        // --- thermo (RapidCFD hConst + perfectGas + sensibleInternalEnergy: es = Cv*T)
        const scalar Tc = ei/Cv;
        const scalar psiNew = scalar(1)/(R*Tc);

        rho[c] = r; rhoU[c] = ru; rhoE[c] = rE; U[c] = u; e[c] = ei;
        T[c] = Tc; psi[c] = psiNew;
        {
            const scalar rPsi = scalar(1.0)/psiNew;
            cOut[c] = sqrt(gamma*rPsi);      // legacy order: sqrt(Cp/Cv * (1/psi))
        }
        p[c] = P_FROM_NEW_PSI ? r/psiNew : r/psiOld;

        if (BUDGET)
        {
            bq[0] = (r - rho0)*Vc;
            bq[1] = (ru.x - ru0.x)*Vc; bq[2] = (ru.y - ru0.y)*Vc; bq[3] = (ru.z - ru0.z)*Vc;
            bq[4] = (rE - rE0)*Vc;
            bq[5] = r*Vc; bq[6] = rE*Vc;
            bq[7] = sqrt(ru.x*ru.x + ru.y*ru.y + ru.z*ru.z)*Vc;
        }

    }   // c < nCells
    if (BUDGET) budgetBlockStore<256, NBQ>(bq, budgetPart);
}

// ---------------------------------------------------------------------------
// 5. boundary thermo (one launch per patch)
// ---------------------------------------------------------------------------
template<bool FIXED_T>
__global__ void boundaryThermoKernel
(
    const label n,
    scalar* __restrict__ eB,
    scalar* __restrict__ TB,
    scalar* __restrict__ psiB,
    const scalar Cv,
    const scalar R
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (FIXED_T)
    {
        const scalar t = TB[i];
        eB[i] = Cv*t;                    // he(p_b, T_b)
        psiB[i] = scalar(1)/(R*t);
    }
    else
    {
        const scalar t = eB[i]/Cv;       // T(he_b) - and, unlike RapidCFD's hePsiThermo,
        TB[i] = t;                       // stored in T, not in he
        psiB[i] = scalar(1)/(R*t);
    }
}

__global__ void boundaryDerivedKernel
(
    const label n,
    const scalar* __restrict__ psiB,
    const scalar* __restrict__ pB,
    const vec3*   __restrict__ UB,
    const scalar* __restrict__ eB,
    scalar* __restrict__ rhoB,
    vec3*   __restrict__ rhoUB,
    scalar* __restrict__ rhoEB
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar rb = psiB[i]*pB[i];
    const vec3 u = UB[i];
    rhoB[i] = rb;
    vec3 ru; ru.x = rb*u.x; ru.y = rb*u.y; ru.z = rb*u.z;
    rhoUB[i] = ru;
    rhoEB[i] = rb*(eB[i] + scalar(0.5)*(u.x*u.x + u.y*u.y + u.z*u.z));
}

// ---------------------------------------------------------------------------
// host-side context
// ---------------------------------------------------------------------------
class fusedStep
{
public:

    label nCells_, nIF_, nBF_;
    std::vector<label> patchOffset_;   // host, size nPatches+1
    label* bStart_;                    // device, nCells+1
    label* bFace_;                     // device, nBF
    scalar* phiB_;                     // device, nBF
    vec3*   phiUpB_;
    scalar* phiEpB_;
    unsigned long long* dMax_;         // device, 1
    double* dSums_;                    // device, 2
    scalar Cv_, R_, gamma_;
    scalar* c_;                        // device, nCells: sound speed (written by the update)
    scalar* dcOverMagSf_;              // device, nIF
    scalar* halfInvV_;                 // device, nCells
    double sumMagSfInt_, sumV_;        // host constants for the mean Courant
    bool arithF32_;                    // EXPERIMENT: flux arithmetic in FP32 (fluxArith float)

    fusedStep(const fvMesh& mesh, const psiThermo& thermo)
    :
        nCells_(mesh.nCells()),
        nIF_(mesh.nInternalFaces()),
        nBF_(0),
        bStart_(nullptr), bFace_(nullptr),
        phiB_(nullptr), phiUpB_(nullptr), phiEpB_(nullptr),
        dMax_(nullptr), dSums_(nullptr),
        Cv_(0), R_(0), gamma_(0),
        c_(nullptr), dcOverMagSf_(nullptr), halfInvV_(nullptr),
        sumMagSfInt_(0), sumV_(0),
        arithF32_(mesh.time().controlDict().lookupOrDefault<word>("fluxArith", "double") == "float")
    {
        // --- boundary CSR: cell -> concatenated boundary-face indices
        const label nP = mesh.boundary().size();
        patchOffset_.assign(nP + 1, 0);
        for (label pi = 0; pi < nP; ++pi)
        {
            patchOffset_[pi + 1] = patchOffset_[pi] + mesh.boundary()[pi].size();
        }
        nBF_ = patchOffset_[nP];
        std::vector<label> fc(nBF_);
        for (label pi = 0; pi < nP; ++pi)
        {
            const label n = mesh.boundary()[pi].size();
            if (n == 0) continue;
            cudaMemcpy
            (
                fc.data() + patchOffset_[pi],
                mesh.boundary()[pi].faceCells().data(),
                n*sizeof(label), cudaMemcpyDeviceToHost
            );
        }
        std::vector<label> start(nCells_ + 1, 0), face(nBF_);
        for (label g = 0; g < nBF_; ++g) start[fc[g] + 1]++;
        for (label c = 0; c < nCells_; ++c) start[c + 1] += start[c];
        std::vector<label> fill(start.begin(), start.end() - 1);
        for (label g = 0; g < nBF_; ++g) face[fill[fc[g]]++] = g;

        cudaMalloc((void**)&bStart_, (nCells_ + 1)*sizeof(label));
        cudaMalloc((void**)&bFace_, (nBF_ > 0 ? nBF_ : 1)*sizeof(label));
        cudaMemcpy(bStart_, start.data(), (nCells_ + 1)*sizeof(label), cudaMemcpyHostToDevice);
        if (nBF_) cudaMemcpy(bFace_, face.data(), nBF_*sizeof(label), cudaMemcpyHostToDevice);
        cudaMalloc((void**)&phiB_,   (nBF_ > 0 ? nBF_ : 1)*sizeof(scalar));
        cudaMalloc((void**)&phiUpB_, (nBF_ > 0 ? nBF_ : 1)*sizeof(vec3));
        cudaMalloc((void**)&phiEpB_, (nBF_ > 0 ? nBF_ : 1)*sizeof(scalar));
        cudaMalloc((void**)&dMax_, sizeof(unsigned long long));
        cudaMalloc((void**)&dSums_, 2*sizeof(double));

        // --- thermo constants, read from RapidCFD's own fields (constant for hConst/perfectGas)
        scalar cp = 0, cv = 0;
        {
            volScalarField Cp(thermo.Cp());
            volScalarField Cvf(thermo.Cv());
            cudaMemcpy(&cp, Cp.getField().data(), sizeof(scalar), cudaMemcpyDeviceToHost);
            cudaMemcpy(&cv, Cvf.getField().data(), sizeof(scalar), cudaMemcpyDeviceToHost);
        }
        Cv_ = cv;
        R_ = cp - cv;
        gamma_ = cp/cv;
        // --- per-face / per-cell constants
        cudaMalloc((void**)&c_, nCells_*sizeof(scalar));
        cudaMalloc((void**)&dcOverMagSf_, (nIF_ > 0 ? nIF_ : 1)*sizeof(scalar));
        cudaMalloc((void**)&halfInvV_, nCells_*sizeof(scalar));
        {
            const int bs = 256;
            dcOverMagSfKernel<<<(nIF_ + bs - 1)/bs, bs>>>
            (
                nIF_,
                mesh.surfaceInterpolation::deltaCoeffs().getField().data(),
                mesh.magSf().getField().data(),
                dcOverMagSf_
            );
            halfInvVKernel<<<(nCells_ + bs - 1)/bs, bs>>>
            (
                nCells_, mesh.V().getField().data(), halfInvV_
            );
            soundSpeedKernel<<<(nCells_ + bs - 1)/bs, bs>>>
            (
                nCells_, thermo.psi().getField().data(), gamma_, c_
            );
            std::vector<scalar> hm(nIF_), hv(nCells_);
            cudaMemcpy(hm.data(), mesh.magSf().getField().data(), nIF_*sizeof(scalar), cudaMemcpyDeviceToHost);
            cudaMemcpy(hv.data(), mesh.V().getField().data(), nCells_*sizeof(scalar), cudaMemcpyDeviceToHost);
            for (label i = 0; i < nIF_; ++i) sumMagSfInt_ += hm[i];
            for (label i = 0; i < nCells_; ++i) sumV_ += hv[i];
        }
        if (arithF32_) Info<< "fusedStep: EXPERIMENT fluxArith float (FP32 flux arithmetic)" << endl;
        Info<< "fusedStep: " << nCells_ << " cells, " << nIF_ << " internal faces, "
            << nBF_ << " boundary faces; Cp " << cp << " Cv " << cv << " R " << R_
            << " gamma " << gamma_ << endl;
    }

    ~fusedStep()
    {
        cudaFree(bStart_); cudaFree(bFace_);
        cudaFree(phiB_); cudaFree(phiUpB_); cudaFree(phiEpB_);
        cudaFree(dMax_); cudaFree(dSums_);
        cudaFree(c_); cudaFree(dcOverMagSf_); cudaFree(halfInvV_);
    }

    //- 2. boundary fluxes for every patch
    void boundaryFluxes
    (
        const fvMesh& mesh,
        const volScalarField& rho, const volVectorField& rhoU, const volVectorField& U,
        const volScalarField& p, const volScalarField& e, surfaceScalarField& phi
    )
    {
        forAll(mesh.boundary(), pi)
        {
            const label n = mesh.boundary()[pi].size();
            if (n == 0) continue;
            const label off = patchOffset_[pi];
            const int bs = 256;
            boundaryFluxKernel<<<(n + bs - 1)/bs, bs>>>
            (
                n,
                rho.boundaryField()[pi].data(),
                reinterpret_cast<const vec3*>(rhoU.boundaryField()[pi].data()),
                reinterpret_cast<const vec3*>(U.boundaryField()[pi].data()),
                p.boundaryField()[pi].data(),
                e.boundaryField()[pi].data(),
                reinterpret_cast<const vec3*>(mesh.Sf().boundaryField()[pi].data()),
                phi.boundaryField()[pi].data(),
                phiB_ + off, phiUpB_ + off, phiEpB_ + off
            );
        }
    }

    //- 1+3. flux kernel; with faceDelta the Courant reduction is folded in
    void flux
    (
        const fvMesh& mesh,
        const volScalarField& rho, const volVectorField& rhoU,
        const volScalarField& e, const volScalarField& psi,
        surfaceScalarField& phi, surfaceVectorField& phiUp,
        surfaceScalarField& phiEp, surfaceScalarField& amaxSf,
        const bool isTadmor, const bool foldCourant
    )
    {
        if (foldCourant)
        {
            cudaMemset(dMax_, 0, sizeof(unsigned long long));
            cudaMemset(dSums_, 0, 2*sizeof(double));
        }
        const int bs = 256;
        (arithF32_ ? fluxCourantKernelArithF32 : fluxCourantKernel)<<<(nIF_ + bs - 1)/bs, bs>>>
        (
            rho.getField().data(),
            reinterpret_cast<const vec3*>(rhoU.getField().data()),
            e.getField().data(), psi.getField().data(), c_,
            mesh.owner().data(), mesh.neighbour().data(),
            reinterpret_cast<const vec3*>(mesh.Sf().getField().data()),
            mesh.magSf().getField().data(),
            mesh.surfaceInterpolation::deltaCoeffs().getField().data(),
            dcOverMagSf_,
            phi.getField().data(),
            reinterpret_cast<vec3*>(phiUp.getField().data()),
            phiEp.getField().data(), amaxSf.getField().data(),
            nIF_, isTadmor ? 1 : 0, foldCourant ? 1 : 0, dMax_, dSums_
        );
    }

    //- read back the folded faceDelta Courant: max rate and mean rate
    scalar foldedCourant(scalar& meanRate)
    {
        unsigned long long bits = 0;
        double sumAdc = 0;
        cudaMemcpy(&bits, dMax_, sizeof(bits), cudaMemcpyDeviceToHost);
        cudaMemcpy(&sumAdc, dSums_, sizeof(double), cudaMemcpyDeviceToHost);
        double mx;
        memcpy(&mx, &bits, sizeof(mx));
        meanRate = (sumMagSfInt_ > 0) ? sumAdc/sumMagSfInt_ : 0;
        return mx;
    }

    //- 3. Courant number: returns max rate (Co/dt); mean rate in meanRate
    scalar courantRate
    (
        const fvMesh& mesh, const surfaceScalarField& amaxSf,
        const bool cellSum, scalar& meanRate
    )
    {
        cudaMemset(dMax_, 0, sizeof(unsigned long long));
        cudaMemset(dSums_, 0, 2*sizeof(double));
        const int bs = 256;
        if (cellSum)
        {
            courantCellSumKernel<256><<<(nCells_ + bs - 1)/bs, bs>>>
            (
                nCells_,
                mesh.lduAddr().ownerStartAddr().data(),
                mesh.lduAddr().losortAddr().data(),
                mesh.lduAddr().losortStartAddr().data(),
                amaxSf.getField().data(),
                halfInvV_,
                dMax_, dSums_
            );
        }
        else
        {
            courantFaceDeltaKernel<256><<<(nIF_ + bs - 1)/bs, bs>>>
            (
                nIF_,
                amaxSf.getField().data(),
                mesh.surfaceInterpolation::deltaCoeffs().getField().data(),
                mesh.magSf().getField().data(),
                dMax_, dSums_
            );
        }
        unsigned long long bits = 0;
        double sums[2] = {0, 0};
        cudaMemcpy(&bits, dMax_, sizeof(bits), cudaMemcpyDeviceToHost);
        cudaMemcpy(sums, dSums_, 2*sizeof(double), cudaMemcpyDeviceToHost);
        double mx;
        memcpy(&mx, &bits, sizeof(mx));
        meanRate = cellSum ? ((sumV_ > 0) ? sums[0]/sumV_ : 0)
                           : ((sums[1] > 0) ? sums[0]/sums[1] : 0);
        return mx;
    }

    //- 4. fused update
    void update
    (
        const fvMesh& mesh,
        const surfaceScalarField& phi, const surfaceVectorField& phiUp,
        const surfaceScalarField& phiEp,
        const scalar dt,
        volScalarField& rho, volVectorField& rhoU, volScalarField& rhoE,
        volVectorField& U, volScalarField& e, volScalarField& T,
        volScalarField& psi, volScalarField& p,
        const scalar rhoMin, const scalar eMin,
        unsigned long long* counts,
        const bool bulletOn, const bool pFromNewPsi, const bulletArgs& bl,
        double* budgetPart = nullptr,
        double* rare = nullptr
    )
    {
        const int bs = 256;      // budgetBlockStore<256> assumes this
        const int gs = (nCells_ + bs - 1)/bs;
        #define FU_ARGS \
            nCells_, \
            mesh.lduAddr().ownerStartAddr().data(), \
            mesh.lduAddr().losortAddr().data(), \
            mesh.lduAddr().losortStartAddr().data(), \
            bStart_, bFace_, \
            phi.getField().data(), \
            reinterpret_cast<const vec3*>(phiUp.getField().data()), \
            phiEp.getField().data(), \
            phiB_, phiUpB_, phiEpB_, \
            mesh.V().getField().data(), dt, \
            rho.getField().data(), \
            reinterpret_cast<vec3*>(rhoU.getField().data()), \
            rhoE.getField().data(), \
            reinterpret_cast<vec3*>(U.getField().data()), \
            e.getField().data(), T.getField().data(), psi.getField().data(), \
            p.getField().data(), c_, gamma_, rhoMin, eMin, Cv_, R_, counts, bl, budgetPart, rare
        if (budgetPart)
        {
            if (bulletOn && pFromNewPsi)  fusedUpdateKernel<true,  true,  true><<<gs, bs>>>(FU_ARGS);
            else if (bulletOn)            fusedUpdateKernel<true,  false, true><<<gs, bs>>>(FU_ARGS);
            else if (pFromNewPsi)         fusedUpdateKernel<false, true,  true><<<gs, bs>>>(FU_ARGS);
            else                          fusedUpdateKernel<false, false, true><<<gs, bs>>>(FU_ARGS);
        }
        else
        {
            if (bulletOn && pFromNewPsi)  fusedUpdateKernel<true,  true,  false><<<gs, bs>>>(FU_ARGS);
            else if (bulletOn)            fusedUpdateKernel<true,  false, false><<<gs, bs>>>(FU_ARGS);
            else if (pFromNewPsi)         fusedUpdateKernel<false, true,  false><<<gs, bs>>>(FU_ARGS);
            else                          fusedUpdateKernel<false, false, false><<<gs, bs>>>(FU_ARGS);
        }
        #undef FU_ARGS
    }

    //- 5. boundary values after the update
    void boundaryValues
    (
        const fvMesh& mesh,
        volScalarField& rho, volVectorField& rhoU, volScalarField& rhoE,
        volVectorField& U, volScalarField& e, volScalarField& T,
        volScalarField& psi, volScalarField& p
    )
    {
        U.correctBoundaryConditions();
        e.correctBoundaryConditions();        // evaluates T on gradient/mixed energy patches
        const int bs = 256;
        forAll(mesh.boundary(), pi)
        {
            const label n = mesh.boundary()[pi].size();
            if (n == 0) continue;
            if (T.boundaryField()[pi].fixesValue())
            {
                boundaryThermoKernel<true><<<(n + bs - 1)/bs, bs>>>
                (
                    n, e.boundaryField()[pi].data(), T.boundaryField()[pi].data(),
                    psi.boundaryField()[pi].data(), Cv_, R_
                );
            }
            else
            {
                boundaryThermoKernel<false><<<(n + bs - 1)/bs, bs>>>
                (
                    n, e.boundaryField()[pi].data(), T.boundaryField()[pi].data(),
                    psi.boundaryField()[pi].data(), Cv_, R_
                );
            }
        }
        p.correctBoundaryConditions();
        forAll(mesh.boundary(), pi)
        {
            const label n = mesh.boundary()[pi].size();
            if (n == 0) continue;
            boundaryDerivedKernel<<<(n + bs - 1)/bs, bs>>>
            (
                n,
                psi.boundaryField()[pi].data(), p.boundaryField()[pi].data(),
                reinterpret_cast<const vec3*>(U.boundaryField()[pi].data()),
                e.boundaryField()[pi].data(),
                rho.boundaryField()[pi].data(),
                reinterpret_cast<vec3*>(rhoU.boundaryField()[pi].data()),
                rhoE.boundaryField()[pi].data()
            );
        }
    }
};

} // End namespace Foam

#endif
