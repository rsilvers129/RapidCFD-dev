/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | Copyright (C) 2011 OpenFOAM Foundation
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

Global
    compressibleCourantNo

Description
    Calculates the mean and maximum wave speed based Courant Numbers.

\*---------------------------------------------------------------------------*/

scalar CoNum = 0.0;
scalar meanCoNum = 0.0;

if (mesh.nInternalFaces())
{
    surfaceScalarField amaxSfbyDelta
    (
        mesh.surfaceInterpolation::deltaCoeffs()*amaxSf
    );

    static const word courantType
    (
        runTime.controlDict().lookupOrDefault<word>("courantType", "faceDelta")
    );
    if (courantType == "cellSum")
    {
        // OpenFOAM (v1906+) rhoCentralFoam definition: 0.5*sum_f(amax|Sf|)/V*dt,
        // the forward-Euler stability measure. The 2.3-era faceDelta form below
        // under-estimates it on irregular cells (44 cells > 1 at maxCo 0.3 on Sean's
        // sd_215141h mesh, CHAOS ENGINEERING_LOG 30dn).
        volScalarField sumAmaxSf(fvc::surfaceSum(amaxSf));
        CoNum =
            0.5*max(sumAmaxSf.dimensionedInternalField()/mesh.V()).value()
           *runTime.deltaTValue();
        meanCoNum =
            0.5*(sum(sumAmaxSf.dimensionedInternalField()).value()
                /sum(mesh.V()).value())
           *runTime.deltaTValue();
    }
    else
    {
        CoNum = max(amaxSfbyDelta/mesh.magSf()).value()*runTime.deltaTValue();

        meanCoNum =
            (sum(amaxSfbyDelta)/sum(mesh.magSf())).value()
           *runTime.deltaTValue();
    }
}

Info<< "Mean and max Courant Numbers = "
    << meanCoNum << " " << CoNum << endl;

// ************************************************************************* //
