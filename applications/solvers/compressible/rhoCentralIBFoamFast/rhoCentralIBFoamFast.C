/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | Copyright (C) 2011-2014 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Application
    rhoCentralFoam

Description
    Density-based compressible flow solver based on central-upwind schemes of
    Kurganov and Tadmor.

    GPU-optimized with fused flux kernel (opus-fused-kernels branch).

\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "psiThermo.H"
#include "turbulenceModel.H"
#include "zeroGradientFvPatchFields.H"
#include "fixedRhoFvPatchScalarField.H"
#include "fusedFlux.H"
#include "fusedViscFlux.H"
#include "fusedPostSolve.H"
#include "movingBullet.H"
#include "floorGuard.H"
#include "budget.H"
#include "fusedStep.H"
#include "fastProbes.H"
#include "customBC.H"
extern "C" void rcperfPoolStats(unsigned long long*, unsigned long long*, unsigned long long*);
#include <nvtx3/nvToolsExt.h>
static bool nvOpen_ = false;
#define NVMARK(s) do { if (nvOpen_) nvtxRangePop(); nvtxRangePushA(s); nvOpen_ = true; } while (0)

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    #include "setRootCase.H"

    #include "createTime.H"
    #include "createMesh.H"
    #include "createFields.H"
    #include "readTimeControls.H"

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

    #include "readFluxScheme.H"

    dimensionedScalar v_zero("v_zero", dimVolume/dimTime, 0.0);

    bool isTadmor = (fluxScheme == "Tadmor");

    // --- perf-branch controls (see docs/RAPIDCFD_PERF_PLAN.md in the CHAOS repo)
    const word nonFinitePolicy
    (
        runTime.controlDict().lookupOrDefault<word>("nonFinitePolicy", "fail")
    );
    const scalar floorFailFraction
    (
        runTime.controlDict().lookupOrDefault<scalar>("floorFailFraction", 1.0)
    );
    const Switch pFromUpdatedPsi
    (
        runTime.controlDict().lookupOrDefault<Switch>("pFromUpdatedPsi", false)
    );
    Info<< "perf controls: nonFinitePolicy " << nonFinitePolicy
        << ", floorFailFraction " << floorFailFraction
        << ", pFromUpdatedPsi " << pFromUpdatedPsi
        << ", inviscid " << inviscid << endl;
    Foam::floorGuard fGuard;

    // --- stage 2: fused inviscid step (fusedStep.H). Default on for inviscid runs.
    const Switch useFused
    (
        runTime.controlDict().lookupOrDefault<Switch>("fusedUpdate", inviscid)
    );
    if (useFused && !inviscid)
    {
        FatalErrorIn(args.executable())
            << "fusedUpdate requires an inviscid run (mu = 0)" << exit(FatalError);
    }
    const bool courantCellSum =
        (runTime.controlDict().lookupOrDefault<word>("courantType", "faceDelta") == "cellSum");
    autoPtr<Foam::fusedStep> fsPtr;
    autoPtr<surfaceScalarField> amaxSfP, phiEpP;
    autoPtr<surfaceVectorField> phiUpP;
    if (useFused)
    {
        fsPtr.reset(new Foam::fusedStep(mesh, thermo));
        amaxSfP.reset(new surfaceScalarField
        (
            IOobject("amaxSf", runTime.timeName(), mesh), mesh,
            dimensionedScalar("amaxSf", dimVolume/dimTime, 0.0)
        ));
        phiEpP.reset(new surfaceScalarField
        (
            IOobject("phiEp", runTime.timeName(), mesh), mesh,
            dimensionedScalar("phiEp", dimEnergy/dimTime, 0.0)
        ));
        phiUpP.reset(new surfaceVectorField
        (
            IOobject("phiUp", runTime.timeName(), mesh), mesh,
            dimensionedVector("phiUp", dimDensity*dimVelocity*dimVolume/dimTime, vector::zero)
        ));
        Info<< "fusedUpdate on: courant " << (courantCellSum ? "cellSum" : "faceDelta") << endl;
        // surface the silent fallback (AGENTS.md): the fused flux is FIRST ORDER (cell values, no reconstruction);
        // fvSchemes interpolationSchemes reconstruct(rho/U/T) entries (e.g. vanLeer) are NOT used by it
        Info<< "fusedUpdate: first-order Kurganov/Tadmor flux from cell values - fvSchemes reconstruct(...) entries"
            << " are ignored by the fused step" << endl;
    }
    volScalarField& Tw = const_cast<volScalarField&>(thermo.T());
    volScalarField& psiw = const_cast<volScalarField&>(thermo.psi());

    // --- Noble-Abel covolume (propellant-gas runs): the FUSED step's equation of state becomes
    //     p = rho R T/(1 - b rho) with e = Cv T. RapidCFD's own thermo stays perfectGas and is not used
    //     for rho/psi/p after this point (the fused path never calls thermo.correct()).
    const scalar covolume
    (
        runTime.controlDict().lookupOrDefault<scalar>("covolume", 0.0)
    );
    if (covolume > 0)
    {
        if (!useFused)
        {
            FatalErrorIn(args.executable())
                << "covolume needs the fused step (fusedUpdate, inviscid)" << exit(FatalError);
        }
        if (runTime.controlDict().lookupOrDefault<Switch>("customBC", false))
        {
            FatalErrorIn(args.executable())
                << "covolume with customBC is not implemented" << exit(FatalError);
        }
        if (runTime.controlDict().lookupOrDefault<word>("fluxArith", "double") != "double")
        {
            FatalErrorIn(args.executable())
                << "covolume with fluxArith float is not implemented" << exit(FatalError);
        }
        fsPtr().initCovolume(mesh, covolume, rho, rhoU, rhoE, U, e, Tw, psiw, p);
        Info<< "Noble-Abel covolume b = " << covolume << " m3/kg: p = rho R T/(1 - b rho), e = Cv T,"
            << " c = sqrt(gamma R T)/(1 - b rho); rho rebuilt from p and T (" << fvc::domainIntegrate(rho).value()
            << " kg in the domain); p from the updated state every step" << endl;
    }
    const Switch debugBoundary
    (
        runTime.controlDict().lookupOrDefault<Switch>("debugBoundary", false)
    );
    autoPtr<Foam::conservationBudget> budgetPtr;
    if (useFused)
    {
        budgetPtr.reset(new Foam::conservationBudget(mesh.nCells(), fsPtr().nBF_, runTime));
    }
    Foam::fastProbes fProbes(mesh, runTime);
    label budgetStep = 0;
    autoPtr<Foam::customBC> cbcPtr;
    if (useFused)
    {
        cbcPtr.reset(new Foam::customBC
        (
            mesh, p, U, thermo.T(),
            runTime.controlDict().lookupOrDefault<Switch>("customBC", false)
        ));
    }
    const bool customBCon = cbcPtr.valid() && cbcPtr().active_;

    // --- impermeable bullet (Fable round 4, step A; bulletMode impermeable). Default stays the
    //     legacy porous enforcement until the tube tests pass.
    const word bulletMode
    (
        runTime.controlDict().lookupOrDefault<word>("bulletMode", "porous")
    );
    const bool impermeable = useFused && bulletActive && bulletMode == "impermeable";
    if (bulletA != 0 && !impermeable)
    {
        FatalErrorIn(args.executable())
            << "bulletProperties velocityEnd (prescribed acceleration) needs bulletMode impermeable" << exit(FatalError);
    }
    scalar hPath = 0, zDomainMin = 0;
    label bulletDtCapped = 0;
    if (impermeable)
    {
        Foam::bulletArgs bl0;
        bl0.C = reinterpret_cast<const Foam::vec3*>(cellC.getField().data());
        bl0.solidMask = solidMask.getField().data();
        bl0.zNose = bulletNoseAt(runTime.value());
        bl0.length = bulletLength; bl0.vBullet = bulletVelAt(runTime.value()); bl0.eSolid = bulletESolid;
        bl0.radii = bulletRadiiPtr; bl0.nBins = bulletNBins; bl0.noSolid = nullptr;
        double remM = 0, remE = 0;
        fsPtr().initImpermeable
        (
            mesh, bl0, bulletVelAt(runTime.value()), rho, rhoU, rhoE, U, e, Tw, psiw, p, eMin.value(), remM, remE,
            !customBCon
        );
        if (customBCon)
        {
            cbcPtr().evaluate(mesh, phi, 0, rho, rhoU, rhoE, U, e, Tw, psiw, p,
                              fsPtr().Cv_, fsPtr().R_);
        }
        Info<< "bulletMode impermeable: emptied the cells inside the bullet at t = " << runTime.timeName()
            << " (removed " << remM << " kg, " << remE << " J of gas the fields put there)" << endl;
        // smallest cell along the bullet's path: the bullet may move at most half of it per step
        // cells whose centre can be inside the bullet (Fable r5: a wider band lets one sliver at a
        // baffle lip throttle the whole transit)
        const scalar rPath = max(bulletRadiiHost);
        std::vector<Foam::vec3> hC(mesh.nCells());
        std::vector<scalar> hV(mesh.nCells());
        cudaMemcpy(hC.data(), cellC.getField().data(), mesh.nCells()*sizeof(Foam::vec3), cudaMemcpyDeviceToHost);
        cudaMemcpy(hV.data(), mesh.V().getField().data(), mesh.nCells()*sizeof(scalar), cudaMemcpyDeviceToHost);
        scalar hmin = GREAT;
        for (label c = 0; c < mesh.nCells(); ++c)
        {
            if (hC[c].x*hC[c].x + hC[c].y*hC[c].y < rPath*rPath)
            {
                hmin = min(hmin, Foam::cbrt(hV[c]));
            }
        }
        hPath = (hmin < GREAT) ? hmin : 0;
        zDomainMin = mesh.bounds().min().z();
        if (!budgetPtr.valid())
        {
            FatalErrorIn(args.executable())
                << "bulletMode impermeable needs the conservation budget (its overflow/hold/donor"
                << " counters live there)" << exit(FatalError);
        }
        fProbes.setSolid(fsPtr().solidFlags());
        Info<< "bulletMode impermeable: a covered cell hands its content to its fluid neighbours, an"
            << " uncovered cell is filled from its neighbours (donor fractions); fluid|solid faces are"
            << " moving walls (exact wall pressure); smallest cell on the path " << hPath
            << " m -> dt <= " << (hPath > 0 ? 0.5*hPath/bulletVMax : 0) << " s while the bullet"
            << " is in the domain" << endl;
    }
    else if (useFused && bulletActive)
    {
        Info<< "bulletMode porous (legacy enforcement: u = v_bullet, e >= eSolid in the slug)" << endl;
    }

    Info<< "\nStarting time loop\n" << endl;

    while (runTime.run())
    {
        fGuard.beginStep();

        if (useFused)
        {
            Foam::fusedStep& fs = fsPtr();
            surfaceScalarField& amaxSfF = amaxSfP();
            surfaceScalarField& phiEpF = phiEpP();
            surfaceVectorField& phiUpF = phiUpP();

            NVMARK("S1_flux");
            if (impermeable) fs.setBulletVelocity(bulletVelAt(runTime.value()));   // moving-wall velocity at t^n
            fs.flux
            (
                mesh, rho, rhoU, e, psi, phi, phiUpF, phiEpF, amaxSfF,
                isTadmor, !courantCellSum
            );
            NVMARK("S2_boundaryFlux");
            fs.boundaryFluxes(mesh, rho, rhoU, U, p, e, phi);

            NVMARK("S3_courant");
            scalar meanRate = 0;
            const scalar maxRate = courantCellSum
                ? fs.courantRate(mesh, amaxSfF, true, meanRate)
                : fs.foldedCourant(meanRate);
            scalar CoNum = maxRate*runTime.deltaTValue();
            scalar meanCoNum = meanRate*runTime.deltaTValue();
            Info<< "Mean and max Courant Numbers = " << meanCoNum << " " << CoNum << endl;
            #include "readTimeControls.H"
            #include "setDeltaT.H"
            if (impermeable && hPath > 0
             && (bulletNoseAt(runTime.value()) + bulletLength) > zDomainMin)
            {
                const scalar dtB = 0.5*hPath/bulletVMax;
                if (runTime.deltaTValue() > dtB)
                {
                    runTime.setDeltaT(dtB);
                    if (bulletDtCapped++ == 0)
                    {
                        Info<< "    dt capped by the bullet half-cell rule (" << dtB << " s)" << endl;
                    }
                }
            }

            runTime++;
            Info<< "Time = " << runTime.timeName() << nl << endl;

            // OLD-TIME STORAGE BEFORE THE KERNEL WRITES (Fable round 3): the kernel writes
            // through getField(), which never calls storeOldTimes(); the first call would
            // otherwise come from correctBoundaryConditions() AFTER the update and store the
            // NEW values as old - silently removing the time derivative of the
            // waveTransmissive (advective) outlet. Touch the non-const accessors first, as the
            // legacy solve()/assignments did.
            if (!customBCon)
            {
                rho.internalField(); rhoU.internalField(); rhoE.internalField();
                U.internalField(); e.internalField(); Tw.internalField();
                psiw.internalField(); p.internalField();
            }

            const bool doBudget = budgetPtr.valid();
            const bool denseBudget = doBudget && budgetPtr().dense(++budgetStep);
            if (doBudget) budgetPtr().beginStep();
            NVMARK("S4_update");
            Foam::bulletArgs bl;
            bl.C = reinterpret_cast<const Foam::vec3*>(cellC.getField().data());
            bl.solidMask = solidMask.getField().data();
            bl.zNose = bulletNoseAt(runTime.value());
            bl.length = bulletLength;
            bl.vBullet = bulletVelAt(runTime.value());
            bl.eSolid = bulletESolid;
            bl.radii = bulletRadiiPtr;
            bl.nBins = bulletNBins;
            bl.noSolid = fs.noSolidFlags();
            fs.update
            (
                mesh, phi, phiUpF, phiEpF, runTime.deltaTValue(),
                rho, rhoU, rhoE, U, e, Tw, psiw, p,
                rhoMin.value(), eMin.value(), fGuard.deviceCounts(),
                bulletActive, (bulletActive || pFromUpdatedPsi || covolume > 0), bl,
                denseBudget ? budgetPtr().updatePartials() : nullptr,
                doBudget ? budgetPtr().rare() : nullptr,
                denseBudget ? budgetPtr().sanity() : nullptr
            );
            if (doBudget)
            {
                budgetPtr().reduce
                (
                    fs.nBF_, fs.phiB_, fs.phiUpB_, fs.phiEpB_, runTime.deltaTValue(), denseBudget,
                    impermeable ? fs.wallRates() : nullptr
                );
            }

            NVMARK("S5_boundaryValues");
            if (customBCon)
            {
                cbcPtr().evaluate(mesh, phi, runTime.deltaTValue(), rho, rhoU, rhoE, U, e, Tw, psiw, p,
                                  fs.Cv_, fs.R_);
            }
            else
            {
                fs.boundaryValues(mesh, rho, rhoU, rhoE, U, e, Tw, psiw, p);
            }
            if (debugBoundary)
            {
                label fc = -1;
                const unsigned long long nb = fs.checkBoundary(mesh, rho, psiw, Tw, p, e, fc);
                if (nb)
                {
                    Info<< "    debugBoundary: " << scalar(nb) << " patch faces with bad rho/psi/T/p/e;"
                        << " first face cell " << fc << endl;
                }
            }

            if (bulletActive && runTime.outputTime())
            {
                Info<< "    bullet: nose z=" << bl.zNose << " tail z=" << (bl.zNose + bulletLength)
                    << "  solid cells=" << gSum(solidMask.internalField()) << endl;
            }
            NVMARK("S6_write_info");
            runTime.write();
        }
        else
        {
        NVMARK("A_rPsi_c_temporaries");
        // --- Compute speed of sound (cell field, needed by fused kernel)
        volScalarField rPsi("rPsi", 1.0/psi);
        volScalarField c("c", sqrt(thermo.Cp()/thermo.Cv()*rPsi));

        // --- Allocate output surface fields for fused kernel ---
        // These are filled by the CUDA kernel for internal faces.
        // Boundary faces are handled by OpenFOAM's boundary conditions.

        surfaceScalarField amaxSf
        (
            IOobject("amaxSf", runTime.timeName(), mesh),
            mesh,
            dimensionedScalar("amaxSf", dimVolume/dimTime, 0.0)
        );

        surfaceScalarField a_pos
        (
            IOobject("a_pos", runTime.timeName(), mesh),
            mesh,
            dimensionedScalar("a_pos", dimless, 0.5)
        );

        surfaceScalarField a_neg
        (
            IOobject("a_neg", runTime.timeName(), mesh),
            mesh,
            dimensionedScalar("a_neg", dimless, 0.5)
        );

        surfaceVectorField U_pos
        (
            IOobject("U_pos", runTime.timeName(), mesh),
            mesh,
            dimensionedVector("U_pos", dimVelocity, vector::zero)
        );

        surfaceVectorField U_neg
        (
            IOobject("U_neg", runTime.timeName(), mesh),
            mesh,
            dimensionedVector("U_neg", dimVelocity, vector::zero)
        );

        surfaceVectorField phiUp
        (
            IOobject("phiUp", runTime.timeName(), mesh),
            mesh,
            dimensionedVector
            (
                "phiUp",
                dimDensity*dimVelocity*dimVolume/dimTime,
                vector::zero
            )
        );

        surfaceScalarField phiEp
        (
            IOobject("phiEp", runTime.timeName(), mesh),
            mesh,
            dimensionedScalar("phiEp", dimEnergy/dimTime, 0.0)
        );

        // --- FUSED FLUX KERNEL ---
        NVMARK("B_fusedFlux");
        // Replaces ~30 separate GPU kernel launches with one:
        //   - 12x fvc::interpolate (rho, rhoU, rPsi, e, c to faces)
        //   - ~18x surface field arithmetic (U, p, phiv, cSf, ap, am, etc.)
        // All computed in a single pass over internal faces.
        //
        // A4: when inviscid AND skipViscStores, use the variant that omits the
        // a_pos/a_neg/U_pos/U_neg per-face stores (dead when there is no viscous
        // flux). Same math otherwise ⇒ bit-identical result, fewer global writes.
        // `skipViscStores false` forces the full path for an apples-to-apples A/B.
        if (inviscid && skipViscStores)
        {
            launchFusedFluxKernelInviscid
            (
                rho, rhoU, e, psi, c, mesh,
                phi, phiUp, phiEp, amaxSf,
                isTadmor
            );
        }
        else
        {
            launchFusedFluxKernel
            (
                rho, rhoU, e, psi, c, mesh,
                phi, phiUp, phiEp, amaxSf,
                a_pos, a_neg, U_pos, U_neg,
                isTadmor
            );
        }

        NVMARK("C_boundaryFlux");
        // --- BOUNDARY FLUX FIX (wopr-cuda) -----------------------------------
        // The fused kernels above fill only INTERNAL faces of phi/phiUp/phiEp;
        // their boundary faces were left at zero, so fvc::div() at boundary
        // cells omitted the physical boundary flux (esp. p*Sf in momentum),
        // producing spurious force at boundary cells (a uniform field would not
        // stay at rest). The KT scheme reduces to the physical face flux at
        // boundaries (pos==neg), so set them to that -- matches CPU rhoCentral.
        forAll(mesh.boundary(), patchi)
        {
            phi.boundaryField()[patchi] =
                rho.boundaryField()[patchi]
               *(U.boundaryField()[patchi] & mesh.Sf().boundaryField()[patchi]);

            phiUp.boundaryField()[patchi] =
                rhoU.boundaryField()[patchi]
               *(U.boundaryField()[patchi] & mesh.Sf().boundaryField()[patchi])
              + p.boundaryField()[patchi]*mesh.Sf().boundaryField()[patchi];

            phiEp.boundaryField()[patchi] =
                (
                    rho.boundaryField()[patchi]
                   *(
                        e.boundaryField()[patchi]
                      + 0.5*(U.boundaryField()[patchi] & U.boundaryField()[patchi])
                    )
                  + p.boundaryField()[patchi]
                )
               *(U.boundaryField()[patchi] & mesh.Sf().boundaryField()[patchi]);
        }
        // ---------------------------------------------------------------------

        NVMARK("D_courant_dt");
        #include "compressibleCourantNo.H"
        #include "readTimeControls.H"
        #include "setDeltaT.H"

        runTime++;

        Info<< "Time = " << runTime.timeName() << nl << endl;

        if (!inviscid)
        {
        NVMARK("E_muEff_tauMC");
            volScalarField muEff(turbulence->muEff());
            volTensorField tauMC("tauMC", muEff*dev2(Foam::T(fvc::grad(U))));
    
        }
        NVMARK("F_rho_solve_floor");
        // --- Solve density
        solve(fvm::ddt(rho) + fvc::div(phi));

        // positivity floor (wopr-cuda): clamp rho>0 BEFORE U=rhoU/rho, else a
        // near-vacuum cell drives U to NaN (observed at t~8.5us on the fine mesh).
        fGuard.clamp(rho, rhoMin.value(), 0);

        NVMARK("G_rhoU_solve_U_BC");
        // --- Solve momentum
        solve(fvm::ddt(rhoU) + fvc::div(phiUp));

        U.dimensionedInternalField() =
            rhoU.dimensionedInternalField()
           /rho.dimensionedInternalField();
        U.correctBoundaryConditions();
        rhoU.boundaryField() = rho.boundaryField()*U.boundaryField();

        if (inviscid)
        {
            NVMARK("J_rhoE_solve");
            solve(fvm::ddt(rhoE) + fvc::div(phiEp));
        }
        else
        {
            volScalarField muEff(turbulence->muEff());
            volTensorField tauMC("tauMC", muEff*dev2(Foam::T(fvc::grad(U))));
        NVMARK("H_rhoBydt_viscU");
            volScalarField rhoBydt(rho/runTime.deltaT());
    
            if (!inviscid)
            {
                solve
                (
                    fvm::ddt(rho, U) - fvc::ddt(rho, U)
                  - fvm::laplacian(muEff, U)
                  - fvc::div(tauMC)
                );
                rhoU = rho*U;
            }
    
            NVMARK("I_snGradU_viscFlux");
            // --- Solve energy (fused viscous flux)
            surfaceVectorField snGradU("snGradU", fvc::snGrad(U));
    
            surfaceScalarField sigmaDotU
            (
                IOobject("sigmaDotU", runTime.timeName(), mesh),
                mesh,
                dimensionedScalar("sigmaDotU", dimEnergy/dimTime, 0.0)
            );
    
            launchFusedViscFluxKernel
            (
                muEff, tauMC, snGradU, mesh,
                a_pos, a_neg, U_pos, U_neg,
                sigmaDotU
            );
    
            NVMARK("J_rhoE_solve");
            solve
            (
                fvm::ddt(rhoE)
              + fvc::div(phiEp)
              - fvc::div(sigmaDotU)
            );
    
        }
        NVMARK("K_EandP_floor_thermo");
        // --- Fused e and p: one kernel (replaces ~8 Thrust launches)
        launchFusedEandP(rho, U, rhoE, psi, e, p);
        // positivity floor (wopr-cuda): clamp internal energy > 0 so T(e) and
        // the sound speed c = sqrt(gamma p/rho) stay real next iteration.
        // e patch values are rebuilt from T by e.correctBoundaryConditions() below and are not
        // meaningful here (RapidCFD hePsiThermo writes T into he on non-fixed-T patches), so only
        // the interior is floored and counted - result-neutral vs the legacy max(e, eMin).
        fGuard.clampInterior(e, eMin.value(), 1);

        e.correctBoundaryConditions();
        thermo.correct();
        if (pFromUpdatedPsi)
        {
            // stock rhoCentralFoam order: p from the psi of the UPDATED T
            p.dimensionedInternalField() =
                rho.dimensionedInternalField()/psi.dimensionedInternalField();
        }
        rhoE.boundaryField() =
            rho.boundaryField()*
            (
                e.boundaryField() + 0.5*magSqr(U.boundaryField())
            );

        if (!inviscid)
        {
            solve
            (
                fvm::ddt(rho, e) - fvc::ddt(rho, e)
              - fvm::laplacian(turbulence->alphaEff(), e)
            );
            thermo.correct();
            // --- Fused rhoE update (replaces ~4 Thrust launches)
            launchFusedRhoEUpdate(rho, e, U, rhoE);
        }

        NVMARK("L_pBC_rhoBC_turb");
        // p internal field already set by fusedPostSolve
        p.correctBoundaryConditions();
        rho.boundaryField() = psi.boundaryField()*p.boundaryField();

        turbulence->correct();

        NVMARK("M_bullet");
        // --- Immersed-boundary bullet: force the moving-solid state ---------
        #include "enforceMovingBullet.H"

        NVMARK("N_write_info");
        runTime.write();

        }   // end legacy (non-fused) step

        fProbes.sample(runTime.value());
        fGuard.endStep();
        Info<< "    "; fGuard.report(Info); Info<< endl;
        if (fGuard.nonFinite() && nonFinitePolicy == "fail")
        {
            fProbes.flush();
            if (fGuard.firstBadCell() >= 0)
            {
                Foam::vec3 xb;
                cudaMemcpy(&xb, reinterpret_cast<const Foam::vec3*>(cellC.getField().data())
                    + fGuard.firstBadCell(), sizeof(xb), cudaMemcpyDeviceToHost);
                Info<< "first non-finite cell " << fGuard.firstBadCell() << " at ("
                    << xb.x << " " << xb.y << " " << xb.z << ")" << endl;
            }
            if (runTime.controlDict().lookupOrDefault<Switch>("dumpOnFailure", false))
            {
                Info<< "dumpOnFailure: writing the failing state at t = " << runTime.timeName() << endl;
                runTime.writeNow();
            }
            FatalErrorIn(args.executable())
                << "non-finite rho or e in " << scalar(fGuard.nonFinite())
                << " cells at t = " << runTime.timeName()
                << " (nonFinitePolicy fail). The legacy floors silently turned"
                << " these into floor values; refusing to continue."
                << exit(FatalError);
        }
        if (budgetPtr.valid() && doBudgetCheck(budgetPtr()))
        {
            Info<< "    "; budgetPtr().report(Info); Info<< endl;
            if (!budgetPtr().ok())
            {
                fProbes.flush();
                budgetPtr().summary(Info);
                FatalErrorIn(args.executable())
                    << "conservation budget / sanity gate failed at t = " << runTime.timeName()
                    << " (budgetTolerance " << budgetPtr().tolerance_ << ", maxTemperature "
                    << budgetPtr().maxTemperature_ << " K, maxSpeed " << budgetPtr().maxSpeed_
                    << " m/s; see the budget line above)"
                    << exit(FatalError);
            }
        }
        if (scalar(fGuard.floorHits()) > floorFailFraction*mesh.nCells())
        {
            fProbes.flush();
            FatalErrorIn(args.executable())
                << scalar(fGuard.floorHits()) << " floor hits in one step at t = "
                << runTime.timeName() << " exceed floorFailFraction "
                << floorFailFraction << " of " << mesh.nCells() << " cells"
                << exit(FatalError);
        }
        Info<< "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
            << "  ClockTime = " << runTime.elapsedClockTime() << " s"
            << nl << endl;
    }
    if (nvOpen_) nvtxRangePop();
    fGuard.summary(Info, mesh.nCells());
    if (budgetPtr.valid()) budgetPtr().summary(Info);
    if (impermeable)
    {
        Info<< "impermeable bullet: dt capped by the half-cell rule on " << bulletDtCapped
            << " steps" << endl;
    }
    fProbes.flush();
    {
        unsigned long long h = 0, m = 0, b = 0;
        rcperfPoolStats(&h, &m, &b);
        Info<< "device pool: " << scalar(h) << " reuses, " << scalar(m)
            << " real cudaMalloc, " << scalar(b)/1048576.0 << " MiB held" << endl;
    }

    Info<< "End\n" << endl;

    return 0;
}

// ************************************************************************* //
