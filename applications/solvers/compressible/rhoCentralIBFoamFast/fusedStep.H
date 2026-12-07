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
#include "wallPolyPatch.H"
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
template<bool IMPERM>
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
    double* __restrict__ sumAdc,
    const unsigned char* __restrict__ solid,   // IMPERM: 1 = inside the bullet at t^n
    const vec3 uWall,                          // IMPERM: bullet velocity
    const scalar gammaW,                       // IMPERM: ratio of specific heats
    const scalar bCov,                         // IMPERM: Noble-Abel covolume b [m3/kg] (0 = perfect gas)
    double* __restrict__ wallRates             // IMPERM: [4] momentum xyz, energy INTO the gas per s
)
{
    const label face = blockIdx.x*blockDim.x + threadIdx.x;
    double rate = 0, adc = 0;
    double gW0 = 0, gW1 = 0, gW2 = 0, gW3 = 0;
    bool isWall = false;
    if (face < nFaces)
    {
        const label o = own[face];
        const label n = nei[face];
        const bool so = IMPERM && solid[o];
        const bool sn = IMPERM && solid[n];
        if (IMPERM && (so || sn))
        {
            // ---- impermeable bullet (Fable round 4, step A): no mass through the bullet surface.
            // solid|solid: nothing crosses. fluid|solid: moving-wall flux from the fluid side only,
            // exact wall pressure (shock for m > 0, isentropic fan for m < 0, 0 beyond cavitation).
            const vec3 sf = Sf[face];
            const scalar mSf = magSfArr[face];
            scalar amaxSfVal = 0;
            if (so && sn)
            {
                phiOut[face] = 0;
                vec3 z; z.x = 0; z.y = 0; z.z = 0;
                phiUpOut[face] = z;
                phiEpOut[face] = 0;
            }
            else
            {
                isWall = true;
                const label F = so ? n : o;            // the fluid cell
                const scalar sgn = sn ? scalar(1) : scalar(-1);   // n_FS = sgn*Sf/|Sf| (fluid -> solid)
                const scalar rhoF = rhoCell[F];
                const vec3 rUF = rhoUCell[F];
                const scalar invR = scalar(1.0)/rhoF;
                const scalar uxF = rUF.x*invR, uyF = rUF.y*invR, uzF = rUF.z*invR;
                const scalar pF = rhoF/psiCell[F];
                const scalar cF = cCell[F];
                const scalar dux = uxF - uWall.x, duy = uyF - uWall.y, duz = uzF - uWall.z;
                const scalar un = sgn*(dux*sf.x + duy*sf.y + duz*sf.z)/mSf;   // into the wall
                // Noble-Abel: the Hugoniot and the isentropes are the perfect-gas ones in v' = v - b,
                // i.e. the same formulas with c' = c (1 - b rho); b = 0 gives c' = c exactly
                const scalar m = un/(cF*(scalar(1) - bCov*rhoF));
                scalar pw;
                if (m >= scalar(0))
                {
                    const scalar a = scalar(0.25)*(gammaW + scalar(1));
                    pw = pF*(scalar(1) + gammaW*a*m*m + gammaW*m*sqrt(scalar(1) + a*a*m*m));
                }
                else
                {
                    const scalar b = scalar(1) + scalar(0.5)*(gammaW - scalar(1))*m;
                    pw = (b > scalar(0)) ? pF*pow(b, scalar(2)*gammaW/(gammaW - scalar(1))) : scalar(0);
                }
                phiOut[face] = 0;
                vec3 fu; fu.x = pw*sf.x; fu.y = pw*sf.y; fu.z = pw*sf.z;
                phiUpOut[face] = fu;
                const scalar fe = pw*(uWall.x*sf.x + uWall.y*sf.y + uWall.z*sf.z);
                phiEpOut[face] = fe;
                amaxSfVal = (cF + sqrt(dux*dux + duy*duy + duz*duz))*mSf;
                // into the gas: the fluid cell loses the face flux if it is the owner (sgn +1)
                gW0 = -sgn*fu.x; gW1 = -sgn*fu.y; gW2 = -sgn*fu.z; gW3 = -sgn*fe;
            }
            amaxSfOut[face] = amaxSfVal;
            if (doCourant)
            {
                rate = amaxSfVal*dcOverMagSf[face];
                adc = deltaCoeffs[face]*amaxSfVal;
            }
        }
        else
        {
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
        }   // fluid|fluid
    }
    if (IMPERM)
    {
        if (__any_sync(0xffffffff, isWall))
        {
            for (int off = 16; off > 0; off >>= 1)
            {
                gW0 += __shfl_down_sync(0xffffffff, gW0, off);
                gW1 += __shfl_down_sync(0xffffffff, gW1, off);
                gW2 += __shfl_down_sync(0xffffffff, gW2, off);
                gW3 += __shfl_down_sync(0xffffffff, gW3, off);
            }
            if ((threadIdx.x & 31) == 0)
            {
                atomicAdd(&wallRates[0], gW0); atomicAdd(&wallRates[1], gW1);
                atomicAdd(&wallRates[2], gW2); atomicAdd(&wallRates[3], gW3);
            }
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

//- Noble-Abel start-up / restart: RapidCFD's perfectGas thermo built rho = p/(R T); rebuild the conserved
//  state from the fields p, T, U and e = Cv T: rho = p/(R T + b p)
__global__ void covolumeInitKernel
(
    const label n, const scalar* __restrict__ p, const scalar* __restrict__ T, const vec3* __restrict__ U,
    const scalar* __restrict__ e, const scalar R, const scalar gamma, const scalar b,
    scalar* __restrict__ rho, vec3* __restrict__ rhoU, scalar* __restrict__ rhoE,
    scalar* __restrict__ psi, scalar* __restrict__ c
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar pi = p[i], Ti = T[i];
    const scalar r = pi/(R*Ti + b*pi);
    const scalar f = scalar(1) - b*r;
    const vec3 u = U[i];
    rho[i] = r;
    psi[i] = r/pi;
    vec3 ru; ru.x = r*u.x; ru.y = r*u.y; ru.z = r*u.z;
    rhoU[i] = ru;
    rhoE[i] = r*(e[i] + scalar(0.5)*(u.x*u.x + u.y*u.y + u.z*u.z));
    c[i] = sqrt(gamma*R*Ti)/f;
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
    scalar* __restrict__ phiEpCat,
    const label* __restrict__ faceCells,
    const unsigned char* __restrict__ solid,  // impermeable bullet: faces of solid cells carry nothing
    scalar* __restrict__ amaxSfBCat,          // courantWalls: rhoCentralFoam boundary amaxSf per face (nullptr: off)
    const scalar gammaB, const scalar bCovB, const int isTadmor,
    const int wallRiemann,                    // 1 on static wall patches with wallRiemann on
    const scalar* __restrict__ rhoCell, const vec3* __restrict__ rhoUCell,
    const scalar* __restrict__ pCell, const scalar* __restrict__ cCell
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (solid && solid[faceCells[i]])
    {
        phiPatch[i] = 0; phiCat[i] = 0;
        vec3 z; z.x = 0; z.y = 0; z.z = 0;
        phiUpCat[i] = z; phiEpCat[i] = 0;
        if (amaxSfBCat) amaxSfBCat[i] = 0;
        return;
    }
    const vec3 U = UB[i];
    const vec3 sf = SfB[i];
    const scalar Un = U.x*sf.x + U.y*sf.y + U.z*sf.z;
    const scalar phiv = rhoB[i]*Un;
    phiPatch[i] = phiv;
    phiCat[i] = phiv;
    const vec3 ru = rhoUB[i];
    scalar pb = pB[i];
    if (amaxSfBCat)
    {
        // rhoCentralFoam's amaxSf on a boundary face (both sides = the boundary state): a slip wall gives 0.5 c|S|
        const scalar rb = rhoB[i];
        const scalar mSf = sqrt(sf.x*sf.x + sf.y*sf.y + sf.z*sf.z);
        const scalar cb = sqrt(gammaB*pb/(rb*(scalar(1) - bCovB*rb)));
        const scalar cSf = cb*mSf;
        const scalar ap = fmax(Un + cSf, scalar(0)), am = fmin(Un - cSf, scalar(0));
        scalar a_pos, aSf;
        if (isTadmor) { a_pos = scalar(0.5); aSf = scalar(-0.5)*fmax(ap, -am); }
        else { const scalar den = ap - am; a_pos = (den > scalar(1e-30)) ? ap/den : scalar(0.5); aSf = am*a_pos; }
        amaxSfBCat[i] = fmax(fabs(a_pos*Un - aSf), fabs((scalar(1) - a_pos)*Un + aSf));
    }
    if (wallRiemann)
    {
        // static wall: exact wall pressure of the mirrored-state Riemann problem (u_w = 0) from the fluid cell,
        // as the bullet's moving-wall faces (shock relation for m > 0, isentropic fan for m < 0), in v' = v - b
        const label F = faceCells[i];
        const scalar rF = rhoCell[F];
        const vec3 rUF = rhoUCell[F];
        const scalar mSf = sqrt(sf.x*sf.x + sf.y*sf.y + sf.z*sf.z);
        const scalar un = (rUF.x*sf.x + rUF.y*sf.y + rUF.z*sf.z)/(rF*mSf);    // into the wall (outward normal)
        const scalar pF = pCell[F];
        const scalar m = un/(cCell[F]*(scalar(1) - bCovB*rF));
        if (m >= scalar(0))
        {
            const scalar a = scalar(0.25)*(gammaB + scalar(1));
            pb = pF*(scalar(1) + gammaB*a*m*m + gammaB*m*sqrt(scalar(1) + a*a*m*m));
        }
        else
        {
            const scalar b = scalar(1) + scalar(0.5)*(gammaB - scalar(1))*m;
            pb = (b > scalar(0)) ? pF*pow(b, scalar(2)*gammaB/(gammaB - scalar(1))) : scalar(0);
        }
    }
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
    double* __restrict__ sums,         // [0] sum(0.5*sum amaxSf) [1] unused (sum V precomputed)
    const unsigned char* __restrict__ solid,  // impermeable bullet: solid cells are not advanced
    const label* __restrict__ bStart,         // courantWalls: cell -> boundary faces (CSR), and their amaxSf
    const label* __restrict__ bFace,
    const scalar* __restrict__ amaxSfB        // nullptr: internal faces only (the default, as before)
)
{
    const label c = blockIdx.x*blockDim.x + threadIdx.x;
    double r = 0, a = 0, v = 0;
    if (c < nCells && !(solid && solid[c]))
    {
        double s = 0;
        for (label f = ownStart[c]; f < ownStart[c+1]; ++f) s += amaxSf[f];
        for (label k = losortStart[c]; k < losortStart[c+1]; ++k) s += amaxSf[losort[k]];
        if (amaxSfB)
        {
            for (label k = bStart[c]; k < bStart[c+1]; ++k) s += amaxSfB[bFace[k]];
        }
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
    const unsigned char* noSolid;   // impermeable bullet: cells on an open boundary are never solid
};

__device__ inline bool bulletInside(const vec3 x, const bulletArgs& bl, const label c)
{
    // a cell with a face on an OPEN (non-wall) patch is never solid: the bullet leaves the domain
    // through that layer, so the outlet BC only ever sees real fluid (2026-12-07: an exiting
    // bullet left invented states on outlet faces -> 0.4 kg of inflow, T > 1e5 K downrange)
    if (bl.noSolid && bl.noSolid[c]) return false;
    const scalar s = x.z - bl.zNose;
    if (s < scalar(0) || s > bl.length) return false;
    scalar fb = s/bl.length*scalar(bl.nBins - 1);
    int i0 = (int)fb;
    if (i0 < 0) i0 = 0;
    if (i0 > bl.nBins - 2) i0 = bl.nBins - 2;
    const scalar frac = fb - scalar(i0);
    const scalar Rs = bl.radii[i0]*(scalar(1) - frac) + bl.radii[i0 + 1]*frac;
    return (x.x*x.x + x.y*x.y <= Rs*Rs);
}

// --- impermeable bullet: cover/uncover transfers (Fable round 4). A cell the bullet covers
//     hands its content to its fluid face-neighbours (area-weighted); a cell it uncovers is
//     filled from its fluid neighbours, donor j giving w V_new/(V_j + sum w V_new) of its whole
//     content (positive, conservative; one equal donor ends at half density). Lists are built
//     with atomics, but every target/donor sums in its own fixed face order -> deterministic.
struct transferArgs
{
    label* cov; label* unc; label* tgt; label* don;
    int* n;                    // [0] covered [1] uncovered [2] targets [3] donors
    unsigned char* event;      // per cell: 1 covered this step, 2 uncovered this step, else 0
    unsigned int* flag;        // per cell: marked as target/donor (cleared after use)
    double* scrA;              // per cell: covered W / uncovered A (fluid face area)
    double* scrB;              // per cell: donor D = sum w V_new
    int cap;
};

//- Noble-Abel equation of state (controlDict covolume b > 0; fused step only):
//    p = rho R T/(1 - b rho),  e = Cv T,  psi = rho/p = (1 - b rho)/(R T),  c = sqrt(gamma R T)/(1 - b rho).
//  1 - b rho <= 0.05 (rho >= 950 kg/m3 at b = 1e-3) is outside the model: psi = NaN, so the non-finite check
//  stops the run loudly at that cell instead of clamping.
__device__ inline scalar covolumeNaN()
{
    return __longlong_as_double(0x7ff8000000000000LL);
}

struct primArgs
{
    vec3* U; scalar* e; scalar* T; scalar* psi; scalar* p; scalar* cOut; scalar* rhoE;
    scalar gamma, eMin, Cv, R, vBullet, eSolid;
    scalar bCov;               // Noble-Abel covolume (0 = perfect gas)
    double* rare; unsigned long long* counts;
    int eFloorSlot;            // rare[] slot for energy added by an e floor (5 in the update, 15 in transfers)
    scalar rhoMin;
};

//- primitives from the conserved state of one cell (same formulas and order as the update tail);
//  an EMPTY cell (solid, content handed over) gets a benign state that no flux ever reads
__device__ inline void writePrimitives
(
    const label c, const scalar r, const vec3 ru, scalar rE, const scalar Vc,
    const primArgs& pa, const bool floorE
)
{
    if (!(r > scalar(0)))
    {
        vec3 u; u.x = 0; u.y = 0; u.z = pa.vBullet;
        const scalar Tc = pa.eSolid/pa.Cv;
        const scalar ps = scalar(1)/(pa.R*Tc);
        pa.U[c] = u; pa.e[c] = pa.eSolid; pa.T[c] = Tc; pa.psi[c] = ps;
        pa.cOut[c] = sqrt(pa.gamma*(scalar(1.0)/ps));
        // p must stay POSITIVE: RapidCFD's wall energy BC evaluates he(p_b, T_b) = hs - p/rho(p, T),
        // which is 0/0 at p = 0 - NaN in the wall e_b, T_b, psi_b, rho_b of covered cells that
        // poisoned the first update after the tail uncovered them (tube test, 2026-12-07)
        pa.p[c] = scalar(1e5);
        return;
    }
    vec3 u; u.x = ru.x/r; u.y = ru.y/r; u.z = ru.z/r;
    const scalar ke = scalar(0.5)*(u.x*u.x + u.y*u.y + u.z*u.z);
    scalar ei = rE/r - ke;
    if (floorE && (!isfinite(ei) || ei < pa.eMin))
    {
        atomicAdd(&pa.counts[isfinite(ei) ? 2 : 3], 1ULL);
        ei = pa.eMin;
        const scalar rEf = r*(ei + ke);
        if (pa.rare && isfinite(rE)) atomicAdd(&pa.rare[pa.eFloorSlot], (rEf - rE)*Vc);
        rE = rEf;
        pa.rhoE[c] = rE;
    }
    const scalar Tc = ei/pa.Cv;
    if (pa.bCov > scalar(0))
    {
        const scalar f = scalar(1) - pa.bCov*r;
        const scalar psiNA = (f > scalar(0.05)) ? f/(pa.R*Tc) : covolumeNaN();
        pa.U[c] = u; pa.e[c] = ei; pa.T[c] = Tc; pa.psi[c] = psiNA;
        pa.cOut[c] = sqrt(pa.gamma*pa.R*Tc)/f;
        pa.p[c] = r/psiNA;
        return;
    }
    const scalar psiNew = scalar(1)/(pa.R*Tc);
    pa.U[c] = u; pa.e[c] = ei; pa.T[c] = Tc; pa.psi[c] = psiNew;
    {
        const scalar rPsi = scalar(1.0)/psiNew;
        pa.cOut[c] = sqrt(pa.gamma*rPsi);
    }
    pa.p[c] = r/psiNew;
}

__device__ inline void listPush(label* list, int* n, const int cap, const label v, double* rare)
{
    const int i = atomicAdd(n, 1);
    if (i < cap) list[i] = v;
    else if (rare) atomicAdd(&rare[14], 1.0);
}

__device__ inline void markOnce(const transferArgs& ta, const label j, label* list, int* n, double* rare)
{
    if (atomicCAS(&ta.flag[j], 0u, 1u) == 0u) listPush(list, n, ta.cap, j, rare);
}

#define TA_FACES(cell, BODY) \
    for (label f_ = ownStart[cell]; f_ < ownStart[cell + 1]; ++f_) { const label nb = nei[f_]; const label fc = f_; BODY } \
    for (label k_ = losortStart[cell]; k_ < losortStart[cell + 1]; ++k_) { const label fc = losort[k_]; const label nb = own[fc]; BODY }

// C1: covered cells - fluid face area W, mark fluid neighbours as targets
__global__ void coverWeightsKernel
(
    const label* __restrict__ ownStart, const label* __restrict__ nei,
    const label* __restrict__ losortStart, const label* __restrict__ losort, const label* __restrict__ own,
    const scalar* __restrict__ magSf, const unsigned char* __restrict__ solid,
    const transferArgs ta, double* rare
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[0] || i >= ta.cap) return;
    const label c = ta.cov[i];
    double W = 0;
    TA_FACES(c, if (!solid[nb] && ta.event[nb] != 2) { W += magSf[fc]; markOnce(ta, nb, ta.tgt, &ta.n[2], rare); })
    ta.scrA[c] = W;
    if (W <= 0 && rare) atomicAdd(&rare[12], 1.0);   // no fluid neighbour: content stays (held)
}

// C2: targets gather the covered neighbours' content (fixed face order)
__global__ void coverGatherKernel
(
    const label* __restrict__ ownStart, const label* __restrict__ nei,
    const label* __restrict__ losortStart, const label* __restrict__ losort, const label* __restrict__ own,
    const scalar* __restrict__ magSf, const scalar* __restrict__ V,
    scalar* __restrict__ rho, vec3* __restrict__ rhoU, scalar* __restrict__ rhoE,
    const transferArgs ta, const primArgs pa
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[2] || i >= ta.cap) return;
    const label j = ta.tgt[i];
    double m = 0, mx = 0, my = 0, mz = 0, en = 0;
    TA_FACES(j, if (ta.event[nb] == 1 && ta.scrA[nb] > 0) { const double w = magSf[fc]/ta.scrA[nb]*V[nb]; m += w*rho[nb]; const vec3 q = rhoU[nb]; mx += w*q.x; my += w*q.y; mz += w*q.z; en += w*rhoE[nb]; })
    const scalar Vj = V[j];
    const scalar r = rho[j] + m/Vj;
    vec3 ru = rhoU[j]; ru.x += mx/Vj; ru.y += my/Vj; ru.z += mz/Vj;
    const scalar rE = rhoE[j] + en/Vj;
    rho[j] = r; rhoU[j] = ru; rhoE[j] = rE;
    writePrimitives(j, r, ru, rE, Vj, pa, true);
    ta.flag[j] = 0;
}

// C3: empty the covered cells whose content was handed over
__global__ void coverClearKernel
(
    scalar* __restrict__ rho, vec3* __restrict__ rhoU, scalar* __restrict__ rhoE,
    const scalar* __restrict__ V, const transferArgs ta, const primArgs pa
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[0] || i >= ta.cap) return;
    const label c = ta.cov[i];
    if (ta.scrA[c] > 0)
    {
        vec3 z; z.x = 0; z.y = 0; z.z = 0;
        rho[c] = 0; rhoU[c] = z; rhoE[c] = 0;
        writePrimitives(c, 0, z, 0, V[c], pa, false);
    }
}

// U1: uncovered cells - donor face area A, mark donors
__global__ void uncoverWeightsKernel
(
    const label* __restrict__ ownStart, const label* __restrict__ nei,
    const label* __restrict__ losortStart, const label* __restrict__ losort, const label* __restrict__ own,
    const scalar* __restrict__ magSf, const unsigned char* __restrict__ solid,
    const transferArgs ta, double* rare
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[1] || i >= ta.cap) return;
    const label k = ta.unc[i];
    double A = 0;
    TA_FACES(k, if (!solid[nb] && ta.event[nb] != 2) { A += magSf[fc]; markOnce(ta, nb, ta.don, &ta.n[3], rare); })
    ta.scrA[k] = A;
    if (A <= 0 && rare) atomicAdd(&rare[13], 1.0);
}

// U2: donors - D = sum over uncovered neighbours of w V_new
__global__ void donorSumKernel
(
    const label* __restrict__ ownStart, const label* __restrict__ nei,
    const label* __restrict__ losortStart, const label* __restrict__ losort, const label* __restrict__ own,
    const scalar* __restrict__ magSf, const scalar* __restrict__ V, const transferArgs ta
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[3] || i >= ta.cap) return;
    const label j = ta.don[i];
    double D = 0;
    TA_FACES(j, if (ta.event[nb] == 2 && ta.scrA[nb] > 0) { D += magSf[fc]/ta.scrA[nb]*V[nb]; })
    ta.scrB[j] = D;
}

// U3: uncovered cells gather their donors' fractions (donor content not yet reduced)
__global__ void uncoverGatherKernel
(
    const label* __restrict__ ownStart, const label* __restrict__ nei,
    const label* __restrict__ losortStart, const label* __restrict__ losort, const label* __restrict__ own,
    const scalar* __restrict__ magSf, const scalar* __restrict__ V, const unsigned char* __restrict__ solid,
    scalar* __restrict__ rho, vec3* __restrict__ rhoU, scalar* __restrict__ rhoE,
    const transferArgs ta, const primArgs pa
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[1] || i >= ta.cap) return;
    const label k = ta.unc[i];
    const scalar Vk = V[k];
    double m = rho[k]*Vk;              // held content (normally 0)
    const vec3 h = rhoU[k];
    double mx = h.x*Vk, my = h.y*Vk, mz = h.z*Vk, en = rhoE[k]*Vk;
    if (ta.scrA[k] > 0)
    {
        TA_FACES(k, if (!solid[nb] && ta.event[nb] != 2) { const double f = magSf[fc]/ta.scrA[k]*Vk/(V[nb] + ta.scrB[nb])*V[nb]; m += f*rho[nb]; const vec3 q = rhoU[nb]; mx += f*q.x; my += f*q.y; mz += f*q.z; en += f*rhoE[nb]; })
    }
    scalar r = m/Vk;
    vec3 ru; ru.x = mx/Vk; ru.y = my/Vk; ru.z = mz/Vk;
    scalar rE = en/Vk;
    if (!(r > scalar(0)))
    {
        // no donor and nothing held (Fable r5 #3): a fluid cell must not be empty - give it the
        // floor state moving with the bullet and book what that adds (rare[16] mass, [15] energy)
        r = pa.rhoMin;
        ru.x = 0; ru.y = 0; ru.z = r*pa.vBullet;
        rE = r*(pa.eSolid + scalar(0.5)*pa.vBullet*pa.vBullet);
        if (pa.rare)
        {
            atomicAdd(&pa.rare[16], r*Vk);
            atomicAdd(&pa.rare[15], rE*Vk);
            atomicAdd(&pa.rare[17], ru.z*Vk);
        }
    }
    rho[k] = r; rhoU[k] = ru; rhoE[k] = rE;
    writePrimitives(k, r, ru, rE, Vk, pa, true);
}

// U4: donors keep V_j/(V_j + D_j) of their content
__global__ void donorScaleKernel
(
    const scalar* __restrict__ V,
    scalar* __restrict__ rho, vec3* __restrict__ rhoU, scalar* __restrict__ rhoE,
    const transferArgs ta, const primArgs pa
)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ta.n[3] || i >= ta.cap) return;
    const label j = ta.don[i];
    const scalar Vj = V[j];
    const scalar sc = Vj/(Vj + ta.scrB[j]);
    const scalar r = rho[j]*sc;
    vec3 ru = rhoU[j]; ru.x *= sc; ru.y *= sc; ru.z *= sc;
    const scalar rE = rhoE[j]*sc;
    rho[j] = r; rhoU[j] = ru; rhoE[j] = rE;
    writePrimitives(j, r, ru, rE, Vj, pa, true);
    ta.flag[j] = 0;
}

__global__ void initSolidKernel
(
    const label nCells, const bulletArgs bl, unsigned char* __restrict__ solid,
    scalar* __restrict__ rho, vec3* __restrict__ rhoU, scalar* __restrict__ rhoE,
    const scalar* __restrict__ V, const primArgs pa, double* __restrict__ removed
)
{
    const label c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const bool in = bulletInside(bl.C[c], bl, c);
    solid[c] = in ? 1 : 0;
    bl.solidMask[c] = in ? scalar(1) : scalar(0);
    if (in)
    {
        // the bullet holds no gas: a fresh start removes the gas the IC put where the bullet sits,
        // and a restart (which rebuilds rho = psi p from the written p = 1e5 of empty cells) gets
        // the same empty cells back - restarts reproduce the uninterrupted run
        atomicAdd(&removed[0], rho[c]*V[c]);
        atomicAdd(&removed[1], rhoE[c]*V[c]);
        vec3 z; z.x = 0; z.y = 0; z.z = 0;
        rho[c] = 0; rhoU[c] = z; rhoE[c] = 0;
        writePrimitives(c, 0, z, 0, V[c], pa, false);
    }
}

template<bool BULLET, bool P_FROM_NEW_PSI, bool BUDGET, bool IMPERM>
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
    const scalar bCov,                         // Noble-Abel covolume (0 = perfect gas)
    unsigned long long* __restrict__ counts,   // rho(below,nonfinite), e(below,nonfinite)
    const bulletArgs bl,
    double* __restrict__ budgetPart,           // [gridDim.x][NBQ] (budget.H), BUDGET only
    double* __restrict__ rare,                 // [NRARE] every step: floor mass, bullet dP, dE
    unsigned char* __restrict__ solid,         // IMPERM: in t^n, out t^{n+1}
    const transferArgs ta,                     // IMPERM: cover/uncover lists
    unsigned long long* __restrict__ sanity    // BUDGET: [0] max T, [1] max |U| (as double bits)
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

        // --- gather the flux divergence (deterministic order); a cell inside the impermeable
        //     bullet at t^n is not advanced: it HOLDS its content until the tail uncovers it
        const bool prevSolid = IMPERM && solid[c];
        if (IMPERM && prevSolid)
        {
            // inside the bullet at t^n: not advanced. Normally EMPTY (content handed over when it was
            // covered); only a cell covered with no fluid neighbour keeps ("holds") its content
            const scalar Vh = V[c];
            const scalar rh = rho[c];
            const vec3 ruh = rhoU[c];
            const scalar rEh = rhoE[c];
            const bool newSolid = bulletInside(bl.C[c], bl, c);
            solid[c] = newSolid ? 1 : 0;
            bl.solidMask[c] = newSolid ? scalar(1) : scalar(0);
            ta.event[c] = newSolid ? 0 : 2;
            if (!newSolid)
            {
                listPush(ta.unc, &ta.n[1], ta.cap, c, rare);
                if (rare) atomicAdd(&rare[7], 1.0);
            }
            primArgs pa;
            pa.U = U; pa.e = e; pa.T = T; pa.psi = psi; pa.p = p; pa.cOut = cOut; pa.rhoE = rhoE;
            pa.gamma = gamma; pa.eMin = eMin; pa.Cv = Cv; pa.R = R; pa.bCov = bCov; pa.vBullet = bl.vBullet;
            pa.eSolid = bl.eSolid; pa.rare = rare; pa.counts = counts;
            pa.eFloorSlot = 5; pa.rhoMin = rhoMin;
            writePrimitives(c, rh, ruh, rEh, Vh, pa, false);
            if (BUDGET)
            {
                bq[5] = rh*Vh; bq[6] = rEh*Vh;
                bq[7] = sqrt(ruh.x*ruh.x + ruh.y*ruh.y + ruh.z*ruh.z)*Vh;
                bq[8] = ruh.x*Vh; bq[9] = ruh.y*Vh; bq[10] = ruh.z*Vh;
            }
        }
        else
        {
        scalar sR = 0, sE = 0;
        scalar sUx = 0, sUy = 0, sUz = 0;
        {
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
        }

        const scalar Vc = V[c];
        const scalar dtV = dt/Vc;
        const scalar rho0 = rho[c];
        const vec3 ru0 = rhoU[c];
        const scalar rE0 = rhoE[c];

        // --- density + counted floor (legacy: solve, then max(rho, rhoMin))
        scalar r = rho0 - dtV*sR;
        if (!isfinite(r))
        {
            atomicAdd(&counts[1], 1ULL);
            atomicCAS(&counts[6], 0ULL, (unsigned long long)(c) + 1ULL);   // first bad cell (diagnostic)
            r = rhoMin;
        }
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
        if (IMPERM)
        {
            // fluid at t^n: advanced normally; if the bullet covers it now, its content is handed
            // to its fluid neighbours by the transfer kernels after this one (no gas is held)
            const bool newSolid = bulletInside(bl.C[c], bl, c);
            solid[c] = newSolid ? 1 : 0;
            bl.solidMask[c] = newSolid ? scalar(1) : scalar(0);
            ta.event[c] = newSolid ? 1 : 0;
            if (newSolid)
            {
                listPush(ta.cov, &ta.n[0], ta.cap, c, rare);
                if (rare) atomicAdd(&rare[6], 1.0);
            }
        }
        else if (BULLET)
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

        rho[c] = r; rhoU[c] = ru; rhoE[c] = rE; U[c] = u; e[c] = ei;
        T[c] = Tc;
        if (bCov > scalar(0))
        {
            // Noble-Abel (see covolumeNaN): always from the new state (the solver forces P_FROM_NEW_PSI)
            const scalar f = scalar(1) - bCov*r;
            const scalar psiNA = (f > scalar(0.05)) ? f/(R*Tc) : covolumeNaN();
            psi[c] = psiNA;
            cOut[c] = sqrt(gamma*R*Tc)/f;
            p[c] = r/psiNA;
        }
        else
        {
            const scalar psiNew = scalar(1)/(R*Tc);
            psi[c] = psiNew;
            {
                const scalar rPsi = scalar(1.0)/psiNew;
                cOut[c] = sqrt(gamma*rPsi);      // legacy order: sqrt(Cp/Cv * (1/psi))
            }
            p[c] = P_FROM_NEW_PSI ? r/psiNew : r/psiOld;
        }

        if (BUDGET)
        {
            bq[0] = (r - rho0)*Vc;
            bq[1] = (ru.x - ru0.x)*Vc; bq[2] = (ru.y - ru0.y)*Vc; bq[3] = (ru.z - ru0.z)*Vc;
            bq[4] = (rE - rE0)*Vc;
            bq[5] = r*Vc; bq[6] = rE*Vc;
            bq[7] = sqrt(ru.x*ru.x + ru.y*ru.y + ru.z*ru.z)*Vc;
            bq[8] = ru.x*Vc; bq[9] = ru.y*Vc; bq[10] = ru.z*Vc;
        }
        }   // fluid at t^n

    }   // c < nCells
    if (BUDGET)
    {
        budgetBlockStore<256, NBQ>(bq, budgetPart);
        // physical sanity on dense steps: max T and max |U| over the cells this block holds
        double tm = 0, um = 0;
        if (c < nCells)
        {
            tm = T[c];
            const vec3 uu = U[c];
            um = sqrt(uu.x*uu.x + uu.y*uu.y + uu.z*uu.z);
            if (!(tm >= 0)) tm = 1e300;          // NaN -> "huge", so the gate fires
            if (!(um >= 0)) um = 1e300;
        }
        for (int off = 16; off > 0; off >>= 1)
        {
            tm = fmax(tm, __shfl_down_sync(0xffffffff, tm, off));
            um = fmax(um, __shfl_down_sync(0xffffffff, um, off));
        }
        if ((threadIdx.x & 31) == 0)
        {
            atomicMaxNonNeg(&sanity[0], tm);
            atomicMaxNonNeg(&sanity[1], um);
        }
    }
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
    scalar* __restrict__ psiB,
    const scalar* __restrict__ pB,
    const vec3*   __restrict__ UB,
    const scalar* __restrict__ eB,
    scalar* __restrict__ rhoB,
    vec3*   __restrict__ rhoUB,
    scalar* __restrict__ rhoEB,
    const scalar* __restrict__ TB,
    const scalar R,
    const scalar bCov               // Noble-Abel: psi_b = 1/(R T_b + b p_b) once p_b is known
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (bCov > scalar(0)) psiB[i] = scalar(1)/(R*TB[i] + bCov*pB[i]);
    const scalar rb = psiB[i]*pB[i];
    const vec3 u = UB[i];
    rhoB[i] = rb;
    vec3 ru; ru.x = rb*u.x; ru.y = rb*u.y; ru.z = rb*u.z;
    rhoUB[i] = ru;
    rhoEB[i] = rb*(eB[i] + scalar(0.5)*(u.x*u.x + u.y*u.y + u.z*u.z));
}

// debug: count patch faces whose rho/psi/T/p/e boundary values are non-finite or rho,T <= 0
__global__ void boundaryCheckKernel
(
    const label n, const label* __restrict__ faceCells,
    const scalar* __restrict__ rhoB, const scalar* __restrict__ psiB, const scalar* __restrict__ TB,
    const scalar* __restrict__ pB, const scalar* __restrict__ eB,
    unsigned long long* __restrict__ out      // [0] count [1] 1 + first cell
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bool b[7] = { !isfinite(rhoB[i]), !isfinite(psiB[i]), !isfinite(TB[i]), !isfinite(pB[i]),
                        !isfinite(eB[i]), !(TB[i] > scalar(0)), rhoB[i] < scalar(0) };
    bool bad = false;
    for (int k = 0; k < 7; ++k) if (b[k]) { atomicAdd(&out[2 + k], 1ULL); bad = true; }
    if (bad)
    {
        atomicAdd(&out[0], 1ULL);
        atomicCAS(&out[1], 0ULL, (unsigned long long)(faceCells[i]) + 1ULL);
    }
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
    scalar bCov_;                      // Noble-Abel covolume [m3/kg] (controlDict covolume; 0 = perfect gas)
    bool courantWalls_;                // controlDict courantWalls: count boundary faces in the cellSum Courant
    bool wallRiemann_;                 // controlDict wallRiemann: exact (dissipative) pressure on static walls
    bool isTadmor_;                    // flux scheme of the last flux() call
    scalar* amaxSfB_;                  // device, nBF: boundary amaxSf (courantWalls)
    scalar* c_;                        // device, nCells: sound speed (written by the update)
    scalar* dcOverMagSf_;              // device, nIF
    scalar* halfInvV_;                 // device, nCells
    double sumMagSfInt_, sumV_;        // host constants for the mean Courant
    bool arithF32_;                    // EXPERIMENT: flux arithmetic in FP32 (fluxArith float)
    bool imperm_;                      // impermeable bullet (bulletMode impermeable)
    unsigned char* solid_;             // device, nCells: inside the bullet at the current time
    double* wallRates_;                // device, 4: wall momentum xyz, energy INTO the gas per s
    vec3 uWall_;
    transferArgs ta_;                  // cover/uncover lists and scratch (impermeable bullet)
    unsigned char* noSolid_;           // device, nCells: 1 = has a face on an open (non-wall) patch
    scalar vBullet_, eSolid_;

    fusedStep(const fvMesh& mesh, const psiThermo& thermo)
    :
        nCells_(mesh.nCells()),
        nIF_(mesh.nInternalFaces()),
        nBF_(0),
        bStart_(nullptr), bFace_(nullptr),
        phiB_(nullptr), phiUpB_(nullptr), phiEpB_(nullptr),
        dMax_(nullptr), dSums_(nullptr),
        Cv_(0), R_(0), gamma_(0), bCov_(0),
        courantWalls_(mesh.time().controlDict().lookupOrDefault<Switch>("courantWalls", false)),
        wallRiemann_(mesh.time().controlDict().lookupOrDefault<Switch>("wallRiemann", false)),
        isTadmor_(false), amaxSfB_(nullptr),
        c_(nullptr), dcOverMagSf_(nullptr), halfInvV_(nullptr),
        sumMagSfInt_(0), sumV_(0),
        arithF32_(mesh.time().controlDict().lookupOrDefault<word>("fluxArith", "double") == "float"),
        imperm_(false), solid_(nullptr), wallRates_(nullptr), vBullet_(0), eSolid_(0),
        noSolid_(nullptr)
    {
        std::memset(&ta_, 0, sizeof(ta_));
        uWall_.x = 0; uWall_.y = 0; uWall_.z = 0;
        cudaMalloc((void**)&wallRates_, 4*sizeof(double));
        cudaMemset(wallRates_, 0, 4*sizeof(double));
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
        if (courantWalls_)
        {
            cudaMalloc((void**)&amaxSfB_, (nBF_ > 0 ? nBF_ : 1)*sizeof(scalar));
            cudaMemset(amaxSfB_, 0, (nBF_ > 0 ? nBF_ : 1)*sizeof(scalar));
        }
        if (courantWalls_ || wallRiemann_)
        {
            Info<< "fusedStep: courantWalls " << courantWalls_ << " (boundary faces in the cellSum Courant), wallRiemann "
                << wallRiemann_ << " (exact wall pressure on static wall patches)" << endl;
        }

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
        if (solid_) cudaFree(solid_);
        if (noSolid_) cudaFree(noSolid_);
        cudaFree(wallRates_);
        if (ta_.cov)
        {
            cudaFree(ta_.cov); cudaFree(ta_.unc); cudaFree(ta_.tgt); cudaFree(ta_.don);
            cudaFree(ta_.n); cudaFree(ta_.event); cudaFree(ta_.flag);
            cudaFree(ta_.scrA); cudaFree(ta_.scrB);
        }
    }

    //- switch on the impermeable bullet, mark the cells inside it at the start time and empty them
    void initImpermeable
    (
        const fvMesh& mesh, const bulletArgs& bl, const scalar vBullet,
        volScalarField& rho, volVectorField& rhoU, volScalarField& rhoE,
        volVectorField& U, volScalarField& e, volScalarField& T, volScalarField& psi,
        volScalarField& p, const scalar eMin, double& removedMass, double& removedEnergy,
        const bool refreshBC = true
    )
    {
        imperm_ = true;
        uWall_.x = 0; uWall_.y = 0; uWall_.z = vBullet;
        vBullet_ = vBullet; eSolid_ = bl.eSolid;
        if (!solid_) cudaMalloc((void**)&solid_, nCells_*sizeof(unsigned char));
        if (!noSolid_)
        {
            std::vector<unsigned char> h(nCells_, 0);
            label nOpen = 0;
            forAll(mesh.boundary(), pi)
            {
                if (mesh.boundary()[pi].type() == "wall") continue;
                const label n = mesh.boundary()[pi].size();
                if (n == 0) continue;
                std::vector<label> fc(n);
                cudaMemcpy(fc.data(), mesh.boundary()[pi].faceCells().data(), n*sizeof(label),
                           cudaMemcpyDeviceToHost);
                for (label i = 0; i < n; ++i) { if (!h[fc[i]]) ++nOpen; h[fc[i]] = 1; }
                Info<< "impermeable bullet: cells next to open patch " << mesh.boundary()[pi].name()
                    << " (" << mesh.boundary()[pi].type() << ") are never solid" << endl;
            }
            cudaMalloc((void**)&noSolid_, nCells_*sizeof(unsigned char));
            cudaMemcpy(noSolid_, h.data(), nCells_*sizeof(unsigned char), cudaMemcpyHostToDevice);
        }
        if (!ta_.cov)
        {
            ta_.cap = int(nCells_/64 > 65536 ? nCells_/64 : 65536);
            cudaMalloc((void**)&ta_.cov, ta_.cap*sizeof(label));
            cudaMalloc((void**)&ta_.unc, ta_.cap*sizeof(label));
            cudaMalloc((void**)&ta_.tgt, ta_.cap*sizeof(label));
            cudaMalloc((void**)&ta_.don, ta_.cap*sizeof(label));
            cudaMalloc((void**)&ta_.n, 4*sizeof(int));
            cudaMalloc((void**)&ta_.event, nCells_*sizeof(unsigned char));
            cudaMalloc((void**)&ta_.flag, nCells_*sizeof(unsigned int));
            cudaMalloc((void**)&ta_.scrA, nCells_*sizeof(double));
            cudaMalloc((void**)&ta_.scrB, nCells_*sizeof(double));
            cudaMemset(ta_.n, 0, 4*sizeof(int));
            cudaMemset(ta_.event, 0, nCells_*sizeof(unsigned char));
            cudaMemset(ta_.flag, 0, nCells_*sizeof(unsigned int));
            cudaMemset(ta_.scrA, 0, nCells_*sizeof(double));
            cudaMemset(ta_.scrB, 0, nCells_*sizeof(double));
        }
        primArgs pa;
        pa.U = reinterpret_cast<vec3*>(U.getField().data());
        pa.e = e.getField().data(); pa.T = T.getField().data(); pa.psi = psi.getField().data();
        pa.p = p.getField().data(); pa.cOut = c_; pa.rhoE = rhoE.getField().data();
        pa.gamma = gamma_; pa.eMin = eMin; pa.Cv = Cv_; pa.R = R_; pa.bCov = bCov_;
        pa.vBullet = vBullet; pa.eSolid = bl.eSolid; pa.rare = nullptr; pa.counts = nullptr;
        pa.eFloorSlot = 5; pa.rhoMin = 0;
        double* dRem = nullptr;
        cudaMalloc((void**)&dRem, 2*sizeof(double));
        cudaMemset(dRem, 0, 2*sizeof(double));
        const int bs = 256;
        bulletArgs bli = bl;
        bli.noSolid = noSolid_;
        initSolidKernel<<<(nCells_ + bs - 1)/bs, bs>>>
        (
            nCells_, bli, solid_, rho.getField().data(),
            reinterpret_cast<vec3*>(rhoU.getField().data()), rhoE.getField().data(),
            mesh.V().getField().data(), pa, dRem
        );
        double h[2] = {0, 0};
        cudaMemcpy(h, dRem, sizeof(h), cudaMemcpyDeviceToHost);
        cudaFree(dRem);
        removedMass = h[0]; removedEnergy = h[1];
        // boundary values of the emptied cells (wall BCs read p, T of the patch-internal cells);
        // with customBC the caller refreshes them (dt = 0) without the BC objects
        if (refreshBC) boundaryValues(mesh, rho, rhoU, rhoE, U, e, T, psi, p);
    }

    const unsigned char* solidFlags() const { return imperm_ ? solid_ : nullptr; }
    const unsigned char* noSolidFlags() const { return imperm_ ? noSolid_ : nullptr; }

    //- debug: report boundary faces with bad thermo values (returns the count)
    unsigned long long checkBoundary
    (
        const fvMesh& mesh, const volScalarField& rho, const volScalarField& psi,
        const volScalarField& T, const volScalarField& p, const volScalarField& e, label& firstCell
    )
    {
        unsigned long long* d = nullptr;
        cudaMalloc((void**)&d, 9*sizeof(unsigned long long));
        cudaMemset(d, 0, 9*sizeof(unsigned long long));
        forAll(mesh.boundary(), pi)
        {
            const label n = mesh.boundary()[pi].size();
            if (n == 0) continue;
            boundaryCheckKernel<<<(n + 255)/256, 256>>>
            (
                n, mesh.boundary()[pi].faceCells().data(),
                rho.boundaryField()[pi].data(), psi.boundaryField()[pi].data(),
                T.boundaryField()[pi].data(), p.boundaryField()[pi].data(),
                e.boundaryField()[pi].data(), d
            );
        }
        unsigned long long h[9];
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        cudaFree(d);
        firstCell = h[1] ? label(h[1] - 1) : -1;
        if (h[0])
        {
            Info<< "    debugBoundary detail: rho nonfinite " << scalar(h[2]) << ", psi " << scalar(h[3])
                << ", T " << scalar(h[4]) << ", p " << scalar(h[5]) << ", e " << scalar(h[6])
                << ", T<=0 " << scalar(h[7]) << ", rho<0 " << scalar(h[8]) << endl;
        }
        return h[0];
    }
    double* wallRates() { return wallRates_; }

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
                phiB_ + off, phiUpB_ + off, phiEpB_ + off,
                mesh.boundary()[pi].faceCells().data(), solidFlags(),
                courantWalls_ ? amaxSfB_ + off : nullptr, gamma_, bCov_, isTadmor_ ? 1 : 0,
                (wallRiemann_ && isA<wallPolyPatch>(mesh.boundaryMesh()[pi])) ? 1 : 0,
                rho.getField().data(), reinterpret_cast<const vec3*>(rhoU.getField().data()),
                p.getField().data(), c_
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
        isTadmor_ = isTadmor;
        cudaMemset(wallRates_, 0, 4*sizeof(double));
        if (arithF32_)
        {
            fluxCourantKernelArithF32<<<(nIF_ + bs - 1)/bs, bs>>>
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
        else if (imperm_)
        {
            fluxCourantKernel<true><<<(nIF_ + bs - 1)/bs, bs>>>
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
                nIF_, isTadmor ? 1 : 0, foldCourant ? 1 : 0, dMax_, dSums_,
                solid_, uWall_, gamma_, bCov_, wallRates_
            );
        }
        else
        {
            fluxCourantKernel<false><<<(nIF_ + bs - 1)/bs, bs>>>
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
                nIF_, isTadmor ? 1 : 0, foldCourant ? 1 : 0, dMax_, dSums_,
                nullptr, uWall_, gamma_, bCov_, nullptr
            );
        }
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
                dMax_, dSums_, solidFlags(),
                bStart_, bFace_, courantWalls_ ? amaxSfB_ : nullptr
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
        double* rare = nullptr,
        unsigned long long* sanity = nullptr
    )
    {
        const int bs = 256;      // budgetBlockStore<256> assumes this
        const int gs = (nCells_ + bs - 1)/bs;
        if (imperm_ && bulletOn) cudaMemset(ta_.n, 0, 4*sizeof(int));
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
            p.getField().data(), c_, gamma_, rhoMin, eMin, Cv_, R_, bCov_, counts, bl, budgetPart, rare, solid_, ta_, \
            sanity
        const bool imp = imperm_ && bulletOn;
        if (budgetPart)
        {
            if (imp && pFromNewPsi)       fusedUpdateKernel<true,  true,  true,  true ><<<gs, bs>>>(FU_ARGS);
            else if (imp)                 fusedUpdateKernel<true,  false, true,  true ><<<gs, bs>>>(FU_ARGS);
            else if (bulletOn && pFromNewPsi)  fusedUpdateKernel<true,  true,  true,  false><<<gs, bs>>>(FU_ARGS);
            else if (bulletOn)            fusedUpdateKernel<true,  false, true,  false><<<gs, bs>>>(FU_ARGS);
            else if (pFromNewPsi)         fusedUpdateKernel<false, true,  true,  false><<<gs, bs>>>(FU_ARGS);
            else                          fusedUpdateKernel<false, false, true,  false><<<gs, bs>>>(FU_ARGS);
        }
        else
        {
            if (imp && pFromNewPsi)       fusedUpdateKernel<true,  true,  false, true ><<<gs, bs>>>(FU_ARGS);
            else if (imp)                 fusedUpdateKernel<true,  false, false, true ><<<gs, bs>>>(FU_ARGS);
            else if (bulletOn && pFromNewPsi)  fusedUpdateKernel<true,  true,  false, false><<<gs, bs>>>(FU_ARGS);
            else if (bulletOn)            fusedUpdateKernel<true,  false, false, false><<<gs, bs>>>(FU_ARGS);
            else if (pFromNewPsi)         fusedUpdateKernel<false, true,  false, false><<<gs, bs>>>(FU_ARGS);
            else                          fusedUpdateKernel<false, false, false, false><<<gs, bs>>>(FU_ARGS);
        }
        #undef FU_ARGS
        if (imp)
        {
            // cover then uncover transfers (small lists; threads past the device count exit)
            primArgs pa;
            pa.U = reinterpret_cast<vec3*>(U.getField().data());
            pa.e = e.getField().data(); pa.T = T.getField().data(); pa.psi = psi.getField().data();
            pa.p = p.getField().data(); pa.cOut = c_; pa.rhoE = rhoE.getField().data();
            pa.gamma = gamma_; pa.eMin = eMin; pa.Cv = Cv_; pa.R = R_; pa.bCov = bCov_;
            pa.vBullet = vBullet_; pa.eSolid = eSolid_; pa.rare = rare; pa.counts = counts;
            pa.eFloorSlot = 15; pa.rhoMin = rhoMin;
            const label* oS = mesh.lduAddr().ownerStartAddr().data();
            const label* nb = mesh.neighbour().data();
            const label* lS = mesh.lduAddr().losortStartAddr().data();
            const label* lo = mesh.lduAddr().losortAddr().data();
            const label* ow = mesh.owner().data();
            const scalar* mS = mesh.magSf().getField().data();
            const scalar* Vp = mesh.V().getField().data();
            scalar* rp = rho.getField().data();
            vec3* rUp = reinterpret_cast<vec3*>(rhoU.getField().data());
            scalar* rEp = rhoE.getField().data();
            const int lg = (ta_.cap + 255)/256;
            coverWeightsKernel<<<lg, 256>>>(oS, nb, lS, lo, ow, mS, solid_, ta_, rare);
            coverGatherKernel<<<lg, 256>>>(oS, nb, lS, lo, ow, mS, Vp, rp, rUp, rEp, ta_, pa);
            coverClearKernel<<<lg, 256>>>(rp, rUp, rEp, Vp, ta_, pa);
            uncoverWeightsKernel<<<lg, 256>>>(oS, nb, lS, lo, ow, mS, solid_, ta_, rare);
            donorSumKernel<<<lg, 256>>>(oS, nb, lS, lo, ow, mS, Vp, ta_);
            uncoverGatherKernel<<<lg, 256>>>(oS, nb, lS, lo, ow, mS, Vp, solid_, rp, rUp, rEp, ta_, pa);
            donorScaleKernel<<<lg, 256>>>(Vp, rp, rUp, rEp, ta_, pa);
        }
    }

    //- prescribed bullet velocity for the moving-wall faces and the empty-cell state (accelerating bullet)
    void setBulletVelocity(const scalar v)
    {
        uWall_.z = v;
        vBullet_ = v;
    }

    //- Noble-Abel covolume b (> 0): set it and rebuild rho, rhoU, rhoE, psi, c and the boundary values from
    //  p, T, U, e (call once, after construction and before the bullet initialisation)
    void initCovolume
    (
        const fvMesh& mesh, const scalar b,
        volScalarField& rho, volVectorField& rhoU, volScalarField& rhoE,
        volVectorField& U, volScalarField& e, volScalarField& T,
        volScalarField& psi, volScalarField& p
    )
    {
        bCov_ = b;
        const int bs = 256;
        covolumeInitKernel<<<(nCells_ + bs - 1)/bs, bs>>>
        (
            nCells_, p.getField().data(), T.getField().data(),
            reinterpret_cast<const vec3*>(U.getField().data()), e.getField().data(),
            R_, gamma_, b, rho.getField().data(),
            reinterpret_cast<vec3*>(rhoU.getField().data()), rhoE.getField().data(),
            psi.getField().data(), c_
        );
        boundaryValues(mesh, rho, rhoU, rhoE, U, e, T, psi, p);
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
                rhoE.boundaryField()[pi].data(),
                T.boundaryField()[pi].data(), R_, bCov_
            );
        }
    }
};

} // End namespace Foam

#endif
