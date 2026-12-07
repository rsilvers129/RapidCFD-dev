/*---------------------------------------------------------------------------*\
  floorGuard.H - counted positivity floors (perf branch, 2026-12-07)

  The fork's floors `rho = max(rho, rhoMin)` and `e = max(e, eMin)` were SILENT:
  a NaN or a below-floor value became the floor with no trace. On the shipped
  inviscid path this hid a NaN source (viscous kernel reading face arrays the
  inviscid flux kernel never wrote): 454 cells pinned at T = 13.94 K by 4 us on
  the 16.5 M-cell reference case (CHAOS ENGINEERING_LOG 30dp).

  clampCounted() applies the same floor to the internal field AND every patch
  (as max() on a GeometricField did) and counts, separately, finite values below
  the floor and non-finite values. The solver reports both every step and fails
  (nonFinitePolicy fail, the default) the first time a non-finite value appears,
  or when floor hits exceed floorFailFraction of the cells in one step.
\*---------------------------------------------------------------------------*/

#ifndef floorGuard_H
#define floorGuard_H

namespace Foam
{

__global__ void clampCountKernel
(
    scalar* __restrict__ x,
    const label n,
    const scalar floorValue,
    unsigned long long* __restrict__ counts   // [0] below floor, [1] non-finite
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const scalar v = x[i];
    if (!isfinite(v))
    {
        atomicAdd(&counts[1], 1ULL);
        x[i] = floorValue;
    }
    else if (v < floorValue)
    {
        atomicAdd(&counts[0], 1ULL);
        x[i] = floorValue;
    }
}

class floorGuard
{
    unsigned long long* dCounts_;        // device: [field][2] interior, then [field][2] patches
    unsigned long long  hStep_[4];       // this step: rho(below,nonfinite), e(below,nonfinite) - interior + patches
    unsigned long long  hPatch_[4];      // this step, patch faces only
    unsigned long long  hTotal_[4];      // whole run
    unsigned long long  worstStepRho_, worstStepE_;
    unsigned long long  firstBad_;       // 1 + index of a cell with non-finite rho this step (fused path)

    static void clampPtr(scalar* p, label n, scalar fv, unsigned long long* c)
    {
        if (n <= 0) return;
        const int bs = 256;
        clampCountKernel<<<(n + bs - 1)/bs, bs>>>(p, n, fv, c);
    }

public:

    floorGuard()
    :
        dCounts_(nullptr), worstStepRho_(0), worstStepE_(0), firstBad_(0)
    {
        cudaMalloc(reinterpret_cast<void**>(&dCounts_), 8*sizeof(unsigned long long));
        cudaMemset(dCounts_, 0, 8*sizeof(unsigned long long));
        for (int k = 0; k < 4; ++k) { hStep_[k] = 0; hTotal_[k] = 0; }
    }

    ~floorGuard() { if (dCounts_) cudaFree(dCounts_); }

    unsigned long long* deviceCounts() { return dCounts_; }

    void beginStep() { cudaMemset(dCounts_, 0, 8*sizeof(unsigned long long)); }

    //- Clamp a volScalarField (internal + all patches); slot 0 = rho, 1 = e
    void clamp(volScalarField& f, const scalar floorValue, const int slot)
    {
        unsigned long long* c = dCounts_ + 2*slot;
        clampPtr(f.getField().data(), f.size(), floorValue, c);
        forAll(f.boundaryField(), patchi)
        {
            clampPtr
            (
                f.boundaryField()[patchi].data(),
                f.boundaryField()[patchi].size(),
                floorValue,
                c + 4
            );
        }
    }

    //- Clamp the interior only (patch values rebuilt by a following BC update)
    void clampInterior(volScalarField& f, const scalar floorValue, const int slot)
    {
        clampPtr(f.getField().data(), f.size(), floorValue, dCounts_ + 2*slot);
    }

    //- Copy this step's counts to the host (one small D2H per step)
    void endStep()
    {
        unsigned long long tmp[8];
        cudaMemcpy(tmp, dCounts_, 8*sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        firstBad_ = tmp[6];
        tmp[6] = 0;                      // slot 6 is the fused path's first-bad-cell marker, not a count
        for (int k = 0; k < 4; ++k) { hStep_[k] = tmp[k] + tmp[k+4]; hPatch_[k] = tmp[k+4]; }
        for (int k = 0; k < 4; ++k) hTotal_[k] += hStep_[k];
        if (hStep_[0] > worstStepRho_) worstStepRho_ = hStep_[0];
        if (hStep_[2] > worstStepE_)   worstStepE_   = hStep_[2];
    }

    unsigned long long rhoFloor() const    { return hStep_[0]; }
    unsigned long long rhoNonFinite() const { return hStep_[1]; }
    unsigned long long eFloor() const      { return hStep_[2]; }
    unsigned long long eNonFinite() const  { return hStep_[3]; }
    unsigned long long nonFinite() const   { return hStep_[1] + hStep_[3]; }
    long firstBadCell() const { return firstBad_ ? long(firstBad_) - 1 : -1; }
    unsigned long long floorHits() const   { return hStep_[0] + hStep_[2]; }

    void report(Ostream& os) const
    {
        os  << "floors: rho " << scalar(hStep_[0]) << " e " << scalar(hStep_[2])
            << "  nonFinite: rho " << scalar(hStep_[1]) << " e " << scalar(hStep_[3])
            << "  (of which patch faces: rho " << scalar(hPatch_[0]) << " e " << scalar(hPatch_[2]) << ")";
    }

    void summary(Ostream& os, const label nCells) const
    {
        os  << "floorGuard summary over the run (cells x steps): rho floor " << scalar(hTotal_[0])
            << ", rho non-finite " << scalar(hTotal_[1])
            << ", e floor " << scalar(hTotal_[2])
            << ", e non-finite " << scalar(hTotal_[3])
            << "; worst single step: rho " << scalar(worstStepRho_) << ", e " << scalar(worstStepE_)
            << " of " << nCells << " cells" << endl;
    }
};

} // End namespace Foam

#endif
