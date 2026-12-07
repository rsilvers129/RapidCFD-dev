/*---------------------------------------------------------------------------*\
  customBC.H - boundary values of the fused step in two kernels per patch
  (perf branch, 2026-12-07; Fable round 4: "the one perf item worth doing")

  Replaces, when EVERY patch is one of the two kinds below, OpenFOAM's per-patch
  BC objects (U, e incl. T, p: ~190 small kernels, 3.0 ms GPU per step on the
  16.5 M-cell case) AND the full-field old-time copies (1.0 ms) that the
  waveTransmissive outlet needs - the outlet's old boundary values are kept here.

    wall    p zeroGradient, U slip, T zeroGradient (e gradientEnergy):
            p_b = p_c, U_b = U_c - (U_c.n) n, e_b = e_c
    outlet  p and U waveTransmissive (advective, Euler ddt), T inletOutlet
            (e mixedEnergy): OpenFOAM 2.3 advectiveFvPatchField::updateCoeffs
            + mixedFvPatchField::evaluate, same order as the BC objects
            (U with the previous psi_b, then e/T, then p with the new psi_b;
            rho_b of the previous step in the advection speed)
  then T_b = e_b/Cv, psi_b = 1/(R T_b), rho_b = psi_b p_b, rhoU_b, rhoE_b.
  Any other patch type -> not used (the solver keeps the BC-object path).
  Equal to the BC-object path to round-off (e of an inflow face is Cv*T_inf
  instead of RapidCFD's hs - p W/rho(p,T), mathematically the same).
\*---------------------------------------------------------------------------*/

#ifndef customBC_H
#define customBC_H

#include <sstream>

namespace Foam
{

__global__ void wallBCKernel
(
    const label n, const label* __restrict__ fc, const vec3* __restrict__ Sf,
    const scalar* __restrict__ magSf,
    const vec3* __restrict__ Uc, const scalar* __restrict__ pc, const scalar* __restrict__ ec,
    vec3* __restrict__ Ub, scalar* __restrict__ pb, scalar* __restrict__ eb, scalar* __restrict__ Tb,
    scalar* __restrict__ psib, scalar* __restrict__ rhob, vec3* __restrict__ rhoUb, scalar* __restrict__ rhoEb,
    const scalar Cv, const scalar R
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label c = fc[i];
    const vec3 s = Sf[i];
    const scalar m = magSf[i];
    const vec3 u = Uc[c];
    const scalar nx = s.x/m, ny = s.y/m, nz = s.z/m;
    const scalar un = u.x*nx + u.y*ny + u.z*nz;
    vec3 ub; ub.x = u.x - un*nx; ub.y = u.y - un*ny; ub.z = u.z - un*nz;
    const scalar p = pc[c];
    const scalar e = ec[c];
    const scalar t = e/Cv;
    const scalar ps = scalar(1)/(R*t);
    const scalar r = ps*p;
    Ub[i] = ub; pb[i] = p; eb[i] = e; Tb[i] = t; psib[i] = ps; rhob[i] = r;
    vec3 ru; ru.x = r*ub.x; ru.y = r*ub.y; ru.z = r*ub.z;
    rhoUb[i] = ru;
    rhoEb[i] = r*(e + scalar(0.5)*(ub.x*ub.x + ub.y*ub.y + ub.z*ub.z));
}

struct outletParams
{
    scalar gammaP, gammaU, pInf, lInfP, lInfU, Tinf;
    vec3 UInf;
};

__global__ void outletBCKernel
(
    const label n, const label* __restrict__ fc, const scalar* __restrict__ magSf,
    const scalar* __restrict__ dc, const scalar* __restrict__ phiB, const scalar dt,
    const outletParams op,
    const vec3* __restrict__ Uc, const scalar* __restrict__ pc, const scalar* __restrict__ ec,
    vec3* __restrict__ UOld, scalar* __restrict__ pOld,
    vec3* __restrict__ Ub, scalar* __restrict__ pb, scalar* __restrict__ eb, scalar* __restrict__ Tb,
    scalar* __restrict__ psib, scalar* __restrict__ rhob, vec3* __restrict__ rhoUb, scalar* __restrict__ rhoEb,
    const scalar Cv, const scalar R
)
{
    const label i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label c = fc[i];
    const scalar phi = phiB[i];
    const scalar rPrev = rhob[i];          // rho_b of the previous step (lookup by the BC object)
    const scalar m = magSf[i];
    const scalar d = dc[i];
    // --- U (waveTransmissive, previous psi_b)
    vec3 ub;
    {
        scalar w = phi/rPrev/m + sqrt(op.gammaU/psib[i]);
        w = (w > scalar(0)) ? w : scalar(0);
        const scalar alpha = w*dt*d;
        const vec3 uo = UOld[i];
        const vec3 u = Uc[c];
        vec3 ref; scalar f;
        if (op.lInfU > 0)
        {
            const scalar k = w*dt/op.lInfU;
            ref.x = (uo.x + k*op.UInf.x)/(scalar(1.0) + k);
            ref.y = (uo.y + k*op.UInf.y)/(scalar(1.0) + k);
            ref.z = (uo.z + k*op.UInf.z)/(scalar(1.0) + k);
            f = (scalar(1.0) + k)/(scalar(1.0) + alpha + k);
        }
        else
        {
            ref = uo;
            f = scalar(1.0)/(scalar(1.0) + alpha);
        }
        ub.x = f*ref.x + (scalar(1.0) - f)*u.x;
        ub.y = f*ref.y + (scalar(1.0) - f)*u.y;
        ub.z = f*ref.z + (scalar(1.0) - f)*u.z;
    }
    // --- T inletOutlet + e mixedEnergy: outflow -> e_b = e_c; inflow -> he(T_inf)
    const scalar vf = scalar(1.0) - ((phi >= scalar(0)) ? scalar(1) : scalar(0));
    const scalar e = vf*(Cv*op.Tinf) + (scalar(1.0) - vf)*ec[c];
    const scalar t = e/Cv;
    const scalar ps = scalar(1)/(R*t);
    // --- p (waveTransmissive, NEW psi_b)
    scalar p;
    {
        scalar w = phi/rPrev/m + sqrt(op.gammaP/ps);
        w = (w > scalar(0)) ? w : scalar(0);
        const scalar alpha = w*dt*d;
        const scalar po = pOld[i];
        scalar ref, f;
        if (op.lInfP > 0)
        {
            const scalar k = w*dt/op.lInfP;
            ref = (po + k*op.pInf)/(scalar(1.0) + k);
            f = (scalar(1.0) + k)/(scalar(1.0) + alpha + k);
        }
        else
        {
            ref = po;
            f = scalar(1.0)/(scalar(1.0) + alpha);
        }
        p = f*ref + (scalar(1.0) - f)*pc[c];
    }
    const scalar r = ps*p;
    Ub[i] = ub; pb[i] = p; eb[i] = e; Tb[i] = t; psib[i] = ps; rhob[i] = r;
    vec3 ru; ru.x = r*ub.x; ru.y = r*ub.y; ru.z = r*ub.z;
    rhoUb[i] = ru;
    rhoEb[i] = r*(e + scalar(0.5)*(ub.x*ub.x + ub.y*ub.y + ub.z*ub.z));
    // old-time values for the next step (OpenFOAM stores the field at runTime++)
    UOld[i] = ub; pOld[i] = p;
}

//- read a scalar/vector entry of a patch field's written dictionary
inline dictionary patchDict(const fvPatchField<scalar>& pf)
{
    OStringStream os; pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}
inline dictionary patchDict(const fvPatchField<vector>& pf)
{
    OStringStream os; pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}

class customBC
{
public:
    bool active_;
    std::vector<int> kind_;              // per patch: 0 wall, 1 outlet
    std::vector<outletParams> op_;
    std::vector<vec3*> UOld_;
    std::vector<scalar*> pOld_;

    customBC
    (
        const fvMesh& mesh, const volScalarField& p, const volVectorField& U, const volScalarField& T,
        const bool wanted
    )
    :
        active_(false)
    {
        if (!wanted) return;
        const label nP = mesh.boundary().size();
        kind_.assign(nP, -1); op_.resize(nP); UOld_.assign(nP, nullptr); pOld_.assign(nP, nullptr);
        bool ok = true;
        for (label pi = 0; pi < nP; ++pi)
        {
            const word tp = p.boundaryField()[pi].type();
            const word tu = U.boundaryField()[pi].type();
            const word tt = T.boundaryField()[pi].type();
            if (tp == "zeroGradient" && tu == "slip" && tt == "zeroGradient")
            {
                kind_[pi] = 0;
            }
            else if (tp == "waveTransmissive" && tu == "waveTransmissive" && tt == "inletOutlet")
            {
                kind_[pi] = 1;
                const dictionary dp(patchDict(p.boundaryField()[pi]));
                const dictionary du(patchDict(U.boundaryField()[pi]));
                const dictionary dtt(patchDict(T.boundaryField()[pi]));
                outletParams& o = op_[pi];
                o.gammaP = readScalar(dp.lookup("gamma"));
                o.gammaU = readScalar(du.lookup("gamma"));
                o.pInf = readScalar(dp.lookup("fieldInf"));
                o.lInfP = dp.lookupOrDefault<scalar>("lInf", -GREAT);
                o.lInfU = du.lookupOrDefault<scalar>("lInf", -GREAT);
                const vector ui(du.lookup("fieldInf"));
                o.UInf.x = ui.x(); o.UInf.y = ui.y(); o.UInf.z = ui.z();
                // inletValue is written as "uniform 293" (or a list - not supported)
                ITstream& iv = dtt.lookup("inletValue");
                word u; iv >> u;
                if (u != "uniform") { ok = false; }
                else { o.Tinf = readScalar(iv); }
                // phiName / rhoName / psiName must be the defaults this kernel uses
                if (dp.lookupOrDefault<word>("phi", "phi") != "phi"
                 || dp.lookupOrDefault<word>("rho", "rho") != "rho"
                 || dp.lookupOrDefault<word>("psi", "thermo:psi") != "thermo:psi"
                 || dtt.lookupOrDefault<word>("phi", "phi") != "phi")
                {
                    ok = false;
                }
                const label n = mesh.boundary()[pi].size();
                cudaMalloc((void**)&UOld_[pi], (n > 0 ? n : 1)*sizeof(vec3));
                cudaMalloc((void**)&pOld_[pi], (n > 0 ? n : 1)*sizeof(scalar));
                if (n)
                {
                    cudaMemcpy(UOld_[pi], U.boundaryField()[pi].data(), n*sizeof(vec3), cudaMemcpyDeviceToDevice);
                    cudaMemcpy(pOld_[pi], p.boundaryField()[pi].data(), n*sizeof(scalar), cudaMemcpyDeviceToDevice);
                }
            }
            else
            {
                Info<< "customBC: patch " << mesh.boundary()[pi].name() << " has p/U/T types "
                    << tp << "/" << tu << "/" << tt << " - not supported, using the BC objects" << endl;
                ok = false;
            }
        }
        const word ddt(mesh.ddtScheme("p"));
        if (ddt != "Euler") { ok = false; Info<< "customBC: ddtScheme " << ddt << " not Euler" << endl; }
        active_ = ok;
        Info<< "customBC: " << (active_ ? "ON" : "off (fallback to BC objects)") << endl;
    }

    ~customBC()
    {
        for (size_t k = 0; k < UOld_.size(); ++k) { if (UOld_[k]) cudaFree(UOld_[k]); if (pOld_[k]) cudaFree(pOld_[k]); }
    }

    //- evaluate all patches. Boundary data are written through CONST accessors (const_cast of the device
    //  pointers): the non-const boundaryField() calls storeOldTimes(), which copies the whole field once a
    //  step if an old-time copy exists - exactly the cost this replaces.
    template<class F> static F* w(const F* p) { return const_cast<F*>(p); }

    void evaluate
    (
        const fvMesh& mesh, const surfaceScalarField& phi, const scalar dt,
        const volScalarField& rho, const volVectorField& rhoU, const volScalarField& rhoE,
        const volVectorField& U, const volScalarField& e, const volScalarField& T,
        const volScalarField& psi, const volScalarField& p,
        const scalar Cv, const scalar R
    )
    {
        const int bs = 256;
        forAll(mesh.boundary(), pi)
        {
            const label n = mesh.boundary()[pi].size();
            if (n == 0) continue;
            const label* fc = mesh.boundary()[pi].faceCells().data();
            vec3* Ub = w(reinterpret_cast<const vec3*>(U.boundaryField()[pi].data()));
            vec3* rUb = w(reinterpret_cast<const vec3*>(rhoU.boundaryField()[pi].data()));
            scalar* pb = w(p.boundaryField()[pi].data());
            scalar* eb = w(e.boundaryField()[pi].data());
            scalar* Tb = w(T.boundaryField()[pi].data());
            scalar* psib = w(psi.boundaryField()[pi].data());
            scalar* rhob = w(rho.boundaryField()[pi].data());
            scalar* rEb = w(rhoE.boundaryField()[pi].data());
            const vec3* Uc = reinterpret_cast<const vec3*>(U.internalField().data());
            const scalar* pc = p.internalField().data();
            const scalar* ec = e.internalField().data();
            if (kind_[pi] == 0)
            {
                wallBCKernel<<<(n + bs - 1)/bs, bs>>>
                (
                    n, fc, reinterpret_cast<const vec3*>(mesh.Sf().boundaryField()[pi].data()),
                    mesh.magSf().boundaryField()[pi].data(),
                    Uc, pc, ec, Ub, pb, eb, Tb, psib, rhob, rUb, rEb, Cv, R
                );
            }
            else
            {
                outletBCKernel<<<(n + bs - 1)/bs, bs>>>
                (
                    n, fc, mesh.magSf().boundaryField()[pi].data(),
                    mesh.boundary()[pi].deltaCoeffs().data(), phi.boundaryField()[pi].data(), dt, op_[pi],
                    Uc, pc, ec, UOld_[pi], pOld_[pi], Ub, pb, eb, Tb, psib, rhob, rUb, rEb, Cv, R
                );
            }
        }
    }
};

} // End namespace Foam

#endif
