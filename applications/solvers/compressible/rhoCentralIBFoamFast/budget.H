/*---------------------------------------------------------------------------*\
  budget.H - per-step conservation budget for the fused step (perf branch,
  2026-12-07)

  Why: a GPU solver that creates mass or energy produces confident, wrong
  pictures. Sean's Gen-4 GPU solver turned ~1.8 g of charge into several grams
  and added ~10 kJ through cover/uncover bookkeeping before anyone looked
  (sean_reference/2026-12-07-gen4/axisym/NOTES.md). This makes the check
  automatic: every step the update kernel reduces, per block and in a fixed
  order (deterministic), the change of mass, momentum and energy of every cell,
  what the density floor added, what the bullet enforcement changed and the
  totals; a second reduction sums the boundary fluxes used by the update. With
  internal faces cancelling pairwise,
      dM + dt*sum(phi_b)   - floorMass = 0
      dP + dt*sum(phiUp_b) - bulletP   = 0
      dE + dt*sum(phiEp_b) - bulletE   = 0
  to round-off. A residual above budgetTolerance (relative, default 1e-9)
  stops the run. Floor mass and bullet work are reported as running totals.

  controlDict: budgetTolerance 1e-9;  budgetInterval 1;  (0 disables)
\*---------------------------------------------------------------------------*/

#ifndef budget_H
#define budget_H

#include <vector>
#include <cmath>

namespace Foam
{

// quantities reduced by the update kernel (per cell, times V)
//  0 dM   1 floorM   2-4 dP   5-7 bulletP   8 dE   9 bulletE   10 M   11 E   12 |P|
#define NBQ 13
// boundary-flux quantities: 0 phi  1-3 phiUp  4 phiEp
#define NBB 5

template<int BS, int NQ>
__device__ inline void budgetBlockStore(double (&q)[NQ], double* __restrict__ out)
{
    #pragma unroll
    for (int k = 0; k < NQ; ++k)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            q[k] += __shfl_down_sync(0xffffffff, q[k], off);
        }
    }
    __shared__ double sh[BS/32][NQ];
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0)
    {
        #pragma unroll
        for (int k = 0; k < NQ; ++k) sh[w][k] = q[k];
    }
    __syncthreads();
    if (threadIdx.x < NQ)
    {
        double s = 0;
        for (int ww = 0; ww < BS/32; ++ww) s += sh[ww][threadIdx.x];
        out[size_t(blockIdx.x)*NQ + threadIdx.x] = s;
    }
}

template<int BS>
__global__ void boundaryFluxSumKernel
(
    const label n,
    const scalar* __restrict__ phiB,
    const vec3*   __restrict__ phiUpB,
    const scalar* __restrict__ phiEpB,
    double* __restrict__ part
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    double q[NBB] = {0, 0, 0, 0, 0};
    if (i < n)
    {
        q[0] = phiB[i];
        const vec3 u = phiUpB[i];
        q[1] = u.x; q[2] = u.y; q[3] = u.z;
        q[4] = phiEpB[i];
    }
    budgetBlockStore<BS, NBB>(q, part);
}

// one block per quantity; fixed summation order -> deterministic
__global__ void reducePartialsKernel
(
    const int nBlocks, const int nq, const double* __restrict__ part, double* __restrict__ out
)
{
    __shared__ double sh[256];
    const int k = blockIdx.x;
    double s = 0;
    for (int b = threadIdx.x; b < nBlocks; b += 256) s += part[size_t(b)*nq + k];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1)
    {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[k] = sh[0];
}

class conservationBudget
{
    label nBlocksU_, nBlocksB_;
    double* dPartU_;
    double* dPartB_;
    double* dOut_;                     // NBQ + NBB
    double h_[NBQ + NBB];
    bool pending_;
    scalar dt_;

public:

    scalar tolerance_;
    label interval_;
    // running totals
    double floorMass_, bulletE_, bulletPz_, outMass_, outEnergy_, M0_;
    double worstM_, worstP_, worstE_;
    label steps_;
    // this step
    double relM_, relP_, relE_;

    conservationBudget(const label nCells, const label nBF, const Time& runTime)
    :
        nBlocksU_((nCells + 255)/256), nBlocksB_((nBF + 255)/256),
        dPartU_(nullptr), dPartB_(nullptr), dOut_(nullptr), pending_(false), dt_(0),
        tolerance_(runTime.controlDict().lookupOrDefault<scalar>("budgetTolerance", 1e-9)),
        interval_(runTime.controlDict().lookupOrDefault<label>("budgetInterval", 1)),
        floorMass_(0), bulletE_(0), bulletPz_(0), outMass_(0), outEnergy_(0), M0_(-1),
        worstM_(0), worstP_(0), worstE_(0), steps_(0), relM_(0), relP_(0), relE_(0)
    {
        cudaMalloc((void**)&dPartU_, size_t(nBlocksU_)*NBQ*sizeof(double));
        cudaMalloc((void**)&dPartB_, size_t(nBlocksB_ > 0 ? nBlocksB_ : 1)*NBB*sizeof(double));
        cudaMalloc((void**)&dOut_, (NBQ + NBB)*sizeof(double));
        cudaMemset(dOut_, 0, (NBQ + NBB)*sizeof(double));
        Info<< "conservation budget: tolerance " << tolerance_ << " (relative, per step), every "
            << interval_ << " step(s)" << endl;
    }

    ~conservationBudget()
    {
        cudaFree(dPartU_); cudaFree(dPartB_); cudaFree(dOut_);
    }

    bool due(const label timeIndex) const
    {
        return interval_ > 0 && (timeIndex % interval_ == 0);
    }

    double* updatePartials() { return dPartU_; }

    //- after the update: reduce the update partials and the boundary fluxes it used
    void reduce(const label nBF, const scalar* phiB, const vec3* phiUpB, const scalar* phiEpB,
                const scalar dt)
    {
        if (nBF > 0)
        {
            boundaryFluxSumKernel<256><<<nBlocksB_, 256>>>(nBF, phiB, phiUpB, phiEpB, dPartB_);
            reducePartialsKernel<<<NBB, 256>>>(nBlocksB_, NBB, dPartB_, dOut_ + NBQ);
        }
        reducePartialsKernel<<<NBQ, 256>>>(nBlocksU_, NBQ, dPartU_, dOut_);
        pending_ = true;
        dt_ = dt;
    }

    bool pending() const { return pending_; }

    bool ok() const
    {
        return relM_ <= tolerance_ && relP_ <= tolerance_ && relE_ <= tolerance_;
    }

    //- read back, check, accumulate (only when this step was reduced). Returns ok().
    bool check()
    {
        if (!pending_) return ok();
        pending_ = false;
        cudaMemcpy(h_, dOut_, (NBQ + NBB)*sizeof(double), cudaMemcpyDeviceToHost);
        const double* q = h_;
        const double* b = h_ + NBQ;
        const double dt = dt_;
        const double M = q[10], E = q[11], Pmag = q[12];
        if (M0_ < 0) M0_ = M - q[0];
        const double rM = q[0] + dt*b[0] - q[1];
        const double rPx = q[2] + dt*b[1] - q[5];
        const double rPy = q[3] + dt*b[2] - q[6];
        const double rPz = q[4] + dt*b[3] - q[7];
        const double rE = q[8] + dt*b[4] - q[9];
        relM_ = std::fabs(rM)/(M > 0 ? M : 1);
        relE_ = std::fabs(rE)/(std::fabs(E) > 0 ? std::fabs(E) : 1);
        // momentum scale: sum|rhoU|V, floored by M*1 m/s so a fluid at rest is not divided by 0
        const double pScale = (Pmag > M ? Pmag : (M > 0 ? M : 1));
        relP_ = std::sqrt(rPx*rPx + rPy*rPy + rPz*rPz)/pScale;
        floorMass_ += q[1];
        bulletE_ += q[9];
        bulletPz_ += q[7];
        outMass_ += dt*b[0];
        outEnergy_ += dt*b[4];
        if (relM_ > worstM_) worstM_ = relM_;
        if (relP_ > worstP_) worstP_ = relP_;
        if (relE_ > worstE_) worstE_ = relE_;
        ++steps_;
        return ok();
    }

    void report(Ostream& os) const
    {
        os  << "budget: residual mass " << relM_ << " momentum " << relP_ << " energy " << relE_
            << " | M " << h_[10] << " kg, floor mass +" << h_[1] << ", bullet dE " << h_[9]
            << " J dPz " << h_[7];
    }

    void summary(Ostream& os) const
    {
        os  << "conservation budget over " << steps_ << " checked steps: worst residual mass "
            << worstM_ << " momentum " << worstP_ << " energy " << worstE_ << nl
            << "    mass: initial " << M0_ << " kg, final " << h_[10] << " kg, out through boundaries "
            << outMass_ << " kg, CREATED BY THE DENSITY FLOOR " << floorMass_ << " kg" << nl
            << "    energy: out through boundaries " << outEnergy_
            << " J, changed by the bullet enforcement " << bulletE_ << " J; bullet z-impulse "
            << bulletPz_ << " N.s" << endl;
    }
};

//- true if this step was reduced (then it has been read back and checked)
inline bool doBudgetCheck(conservationBudget& b)
{
    if (!b.pending()) return false;
    b.check();
    return true;
}

} // End namespace Foam

#endif
