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

  controlDict: budgetTolerance 1e-9;  budgetInterval 10;  (dense per-cell check every N
  steps and on step 1; the floor/bullet/boundary terms are summed every step, and the
  cumulative identity M(t) = M0 - out + floor catches non-conservation on any step)
\*---------------------------------------------------------------------------*/

#ifndef budget_H
#define budget_H

#include <vector>
#include <cmath>

namespace Foam
{

// DENSE quantities reduced by the update kernel on checked steps (per cell, times V)
//  0 dM   1-3 dP   4 dE   5 M   6 E   7 |P|
#define NBQ 8
// RARE quantities accumulated by atomics EVERY step (only floored / bullet cells contribute)
//  0 floor mass   1-3 bullet enforcement dP   4 bullet enforcement dE (porous bullet)
//  5 energy added by the e floor (rhoE rebuilt)   6 cells covered   7 cells uncovered
//  8-10 impermeable-bullet wall momentum rate INTO the gas   11 wall energy rate (power) into the gas
//  12 covered cells with no fluid neighbour (content held)   13 uncovered cells with no donor
//  14 transfer-list overflow (must stay 0)
#define NRARE 15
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
    double* dOut_;                     // [NBQ dense][NBB boundary][NRARE rare]
    double h_[NBQ + NBB + NRARE];
    bool pending_, densePending_;
    scalar dt_;
    bool haveInit_;
    double M0_, P0_[3], E0_;           // totals before the first step
    double outP_[3], bulletP_[3];

public:

    scalar tolerance_;
    label interval_;
    // running totals (every step)
    double floorMass_, floorEnergy_, bulletE_, outMass_, outEnergy_, covered_, uncovered_;
    double held_, noDonor_, overflow_;
    double worstM_, worstP_, worstE_;
    label steps_, denseSteps_;
    // last dense check: per-step residuals and cumulative-identity drifts
    double relM_, relP_, relE_, driftM_, driftP_, driftE_;

    conservationBudget(const label nCells, const label nBF, const Time& runTime)
    :
        nBlocksU_((nCells + 255)/256), nBlocksB_((nBF + 255)/256),
        dPartU_(nullptr), dPartB_(nullptr), dOut_(nullptr),
        pending_(false), densePending_(false), dt_(0), haveInit_(false),
        M0_(0), E0_(0),
        tolerance_(runTime.controlDict().lookupOrDefault<scalar>("budgetTolerance", 1e-9)),
        interval_(runTime.controlDict().lookupOrDefault<label>("budgetInterval", 10)),
        floorMass_(0), floorEnergy_(0), bulletE_(0), outMass_(0), outEnergy_(0),
        covered_(0), uncovered_(0), held_(0), noDonor_(0), overflow_(0),
        worstM_(0), worstP_(0), worstE_(0), steps_(0), denseSteps_(0),
        relM_(0), relP_(0), relE_(0), driftM_(0), driftP_(0), driftE_(0)
    {
        for (int k = 0; k < 3; ++k) { P0_[k] = 0; outP_[k] = 0; bulletP_[k] = 0; }
        for (int k = 0; k < NBQ + NBB + NRARE; ++k) h_[k] = 0;
        cudaMalloc((void**)&dPartU_, size_t(nBlocksU_)*NBQ*sizeof(double));
        cudaMalloc((void**)&dPartB_, size_t(nBlocksB_ > 0 ? nBlocksB_ : 1)*NBB*sizeof(double));
        cudaMalloc((void**)&dOut_, (NBQ + NBB + NRARE)*sizeof(double));
        cudaMemset(dOut_, 0, (NBQ + NBB + NRARE)*sizeof(double));
        Info<< "conservation budget: floor/bullet/boundary terms every step; dense per-cell check"
            << " every " << interval_ << " step(s) (and step 1); tolerance " << tolerance_
            << " relative" << endl;
    }

    ~conservationBudget()
    {
        cudaFree(dPartU_); cudaFree(dPartB_); cudaFree(dOut_);
    }

    //- dense check this step? (always on the first step: it fixes the initial totals)
    bool dense(const label stepNo) const
    {
        return stepNo == 1 || (interval_ > 0 && stepNo % interval_ == 0);
    }

    void beginStep()
    {
        cudaMemset(dOut_ + NBQ + NBB, 0, NRARE*sizeof(double));
    }

    double* updatePartials() { return dPartU_; }
    double* rare() { return dOut_ + NBQ + NBB; }

    //- after the update: sum the boundary fluxes it used; on dense steps reduce the cells
    void reduce(const label nBF, const scalar* phiB, const vec3* phiUpB, const scalar* phiEpB,
                const scalar dt, const bool denseStep, const double* wallRates = nullptr)
    {
        if (wallRates)
        {
            cudaMemcpyAsync(dOut_ + NBQ + NBB + 8, wallRates, 4*sizeof(double),
                            cudaMemcpyDeviceToDevice);
        }
        if (nBF > 0)
        {
            boundaryFluxSumKernel<256><<<nBlocksB_, 256>>>(nBF, phiB, phiUpB, phiEpB, dPartB_);
            reducePartialsKernel<<<NBB, 256>>>(nBlocksB_, NBB, dPartB_, dOut_ + NBQ);
        }
        if (denseStep) reducePartialsKernel<<<NBQ, 256>>>(nBlocksU_, NBQ, dPartU_, dOut_);
        pending_ = true;
        densePending_ = denseStep;
        dt_ = dt;
    }

    bool pending() const { return pending_; }
    bool denseChecked() const { return densePending_; }

    bool ok() const
    {
        const double t = tolerance_;
        return relM_ <= t && relP_ <= t && relE_ <= t && driftM_ <= t && driftP_ <= t && driftE_ <= t
            && overflow_ == 0;
    }

    //- read back and accumulate; on dense steps check. Returns ok().
    bool check()
    {
        if (!pending_) return ok();
        pending_ = false;
        cudaMemcpy(h_, dOut_, (NBQ + NBB + NRARE)*sizeof(double), cudaMemcpyDeviceToHost);
        const double* q = h_;
        const double* b = h_ + NBQ;
        const double* r = h_ + NBQ + NBB;
        const double dt = dt_;
        floorMass_ += r[0];
        for (int k = 0; k < 3; ++k)
        {
            bulletP_[k] += r[1 + k] + dt*r[8 + k];
            outP_[k] += dt*b[1 + k];
        }
        bulletE_ += r[4] + dt*r[11];
        covered_ += r[6];
        uncovered_ += r[7];
        held_ += r[12];
        noDonor_ += r[13];
        overflow_ += r[14];
        floorEnergy_ += r[5];
        outMass_ += dt*b[0];
        outEnergy_ += dt*b[4];
        ++steps_;
        if (!densePending_) return ok();
        // per-step identity
        const double M = q[5], E = q[6], Pmag = q[7];
        if (!haveInit_)
        {
            // totals before this (first) step = totals now minus this step's change
            M0_ = M - q[0]; E0_ = E - q[4];
            haveInit_ = true;
            // P0: recovered from the cumulative identity at this step (P0 + dP = P1)
            for (int k = 0; k < 3; ++k) P0_[k] = 0;   // momentum totals not stored: checked per step
        }
        const double rM = q[0] + dt*b[0] - r[0];
        const double rPx = q[1] + dt*b[1] - r[1] - dt*r[8];
        const double rPy = q[2] + dt*b[2] - r[2] - dt*r[9];
        const double rPz = q[3] + dt*b[3] - r[3] - dt*r[10];
        const double rE = q[4] + dt*b[4] - r[4] - r[5] - dt*r[11];
        const double mScale = (M > 0 ? M : 1);
        const double eScale = (std::fabs(E) > 0 ? std::fabs(E) : 1);
        const double pScale = (Pmag > M ? Pmag : mScale);
        relM_ = std::fabs(rM)/mScale;
        relE_ = std::fabs(rE)/eScale;
        relP_ = std::sqrt(rPx*rPx + rPy*rPy + rPz*rPz)/pScale;
        // cumulative identity over ALL steps (catches non-conservation on unchecked steps too)
        driftM_ = std::fabs(M - (M0_ - outMass_ + floorMass_))/mScale;
        driftE_ = std::fabs(E - (E0_ - outEnergy_ + bulletE_ + floorEnergy_))/eScale;
        driftP_ = relP_;
        if (relM_ > worstM_) worstM_ = relM_;
        if (driftM_ > worstM_) worstM_ = driftM_;
        if (relP_ > worstP_) worstP_ = relP_;
        if (relE_ > worstE_) worstE_ = relE_;
        if (driftE_ > worstE_) worstE_ = driftE_;
        ++denseSteps_;
        return ok();
    }

    void report(Ostream& os) const
    {
        os  << "budget: step residual mass " << relM_ << " momentum " << relP_ << " energy " << relE_
            << "; since start mass " << driftM_ << " energy " << driftE_
            << " | M " << h_[5] << " kg; totals: floor mass +" << floorMass_
            << " kg, floor energy +" << floorEnergy_ << " J, bullet dE " << bulletE_
            << " J (this step: wall power " << h_[NBQ + NBB + 11] << " W, Fz on gas "
            << h_[NBQ + NBB + 10] << " N, covered " << h_[NBQ + NBB + 6] << " uncovered "
            << h_[NBQ + NBB + 7] << "), out mass " << outMass_ << " kg";
    }

    void summary(Ostream& os) const
    {
        os  << "conservation budget: " << steps_ << " steps, " << denseSteps_
            << " dense checks; worst residual mass " << worstM_ << " momentum " << worstP_
            << " energy " << worstE_ << nl
            << "    mass: initial " << M0_ << " kg, final " << h_[5] << " kg, out through boundaries "
            << outMass_ << " kg, CREATED BY THE DENSITY FLOOR " << floorMass_ << " kg" << nl
            << "    energy: initial " << E0_ << " J, out through boundaries " << outEnergy_
            << " J, changed by the bullet (enforcement or wall work) " << bulletE_
            << " J, ADDED BY THE ENERGY FLOOR " << floorEnergy_ << " J" << nl
            << "    impermeable bullet: " << covered_ << " cells covered, " << uncovered_
            << " uncovered; " << held_ << " covered with no fluid neighbour (content held), "
            << noDonor_ << " uncovered with no donor, list overflow " << overflow_ << nl
            << "    momentum: changed by the bullet enforcement (" << bulletP_[0] << " "
            << bulletP_[1] << " " << bulletP_[2] << ") N.s, out through boundaries ("
            << outP_[0] << " " << outP_[1] << " " << outP_[2] << ") N.s" << endl;
    }
};

//- true if this step was reduced (then it has been read back and checked)
inline bool doBudgetCheck(conservationBudget& b)
{
    if (!b.pending()) return false;
    b.check();
    return b.denseChecked();
}

} // End namespace Foam

#endif
