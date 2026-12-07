/*---------------------------------------------------------------------------*\
  fastProbes.H - per-step point probes gathered on the device (perf branch,
  2026-12-07)

  RapidCFD's `probes` function object copies whole fields to the host each time
  it samples: per-step probes of p and T on the 16.5 M-cell reference case took
  the step from 14 ms to ~115 ms. This class samples the same thing (the value
  of the cell that contains each location, mesh.findCell, as `probes` does) in
  one tiny kernel per step into a device buffer that is flushed to the host
  every `flushSteps` steps and at the end. Files use the OpenFOAM probes format,
  so existing readers work:   postProcessing/fastProbes/<startTime>/<field>

  controlDict:
      fastProbes
      {
          fields     (p T U);          // volScalarField or volVectorField names
          locations  ((0 0 0.114) (0 0 0.05));
          flushSteps 4096;             // optional
      }
  A location that is in no cell is skipped with a warning (as `probes` does).
\*---------------------------------------------------------------------------*/

#ifndef fastProbes_H
#define fastProbes_H

#include <vector>
#include <string>
#include <fstream>
#include <iomanip>

namespace Foam
{

struct fastProbeArgs
{
    const double* f[8];     // field data (device)
    int comps[8];           // 1 scalar, 3 vector
    int off[8];             // column offset of field k in a buffer row
    int nF;
};

__global__ void fastProbeGatherKernel
(
    const int nP, const int rowLen, const label* __restrict__ cells,
    const fastProbeArgs a, double* __restrict__ row,
    const unsigned char* __restrict__ solid      // impermeable bullet: NaN while a probe cell is covered
)
{
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= nP*rowLen) return;
    // t enumerates (field k, probe i, component j) in buffer order
    int col = t;
    for (int k = 0; k < a.nF; ++k)
    {
        const int w = nP*a.comps[k];
        if (col < w)
        {
            const int i = col/a.comps[k];
            const int j = col - i*a.comps[k];
            row[a.off[k] + col] = (solid && solid[cells[i]])
                ? __longlong_as_double(0x7ff8000000000000ULL)      // quiet NaN: "inside the bullet"
                : a.f[k][cells[i]*a.comps[k] + j];
            return;
        }
        col -= w;
    }
}

class fastProbes
{
    const fvMesh& mesh_;
    bool active_;
    std::vector<word> fieldNames_;
    std::vector<int> comps_;
    std::vector<point> locs_;          // located probes only
    std::vector<label> cells_;
    label* dCells_;
    int rowLen_;                       // values per step (all fields, probes, components)
    int flushSteps_;
    double* dBuf_;                     // flushSteps_ x rowLen_
    std::vector<double> hBuf_, times_;
    int slot_;
    std::string dir_;
    bool headerDone_;
    const unsigned char* solid_;       // device solid flags (impermeable bullet) or null

    const double* fieldPtr(const word& name, int& nc) const
    {
        if (mesh_.foundObject<volScalarField>(name))
        {
            nc = 1;
            return mesh_.lookupObject<volScalarField>(name).getField().data();
        }
        if (mesh_.foundObject<volVectorField>(name))
        {
            nc = 3;
            return reinterpret_cast<const double*>
            (
                mesh_.lookupObject<volVectorField>(name).getField().data()
            );
        }
        nc = 0;
        return nullptr;
    }

    void writeHeaders()
    {
        mkDir(fileName(dir_));
        for (size_t k = 0; k < fieldNames_.size(); ++k)
        {
            std::ofstream os((dir_ + "/" + fieldNames_[k]).c_str());
            for (size_t i = 0; i < locs_.size(); ++i)
            {
                os << "# Probe " << i << " (" << locs_[i].x() << " " << locs_[i].y()
                   << " " << locs_[i].z() << ")  cell " << cells_[i] << "\n";
            }
            os << "# samples are NaN while the probe cell is inside the (impermeable) bullet\n";
            os << "#" << std::setw(15) << "Probe";
            for (size_t i = 0; i < locs_.size(); ++i) os << std::setw(16) << i;
            os << "\n#" << std::setw(15) << "Time" << "\n";
        }
        headerDone_ = true;
    }

public:

    fastProbes(const fvMesh& mesh, const Time& runTime)
    :
        mesh_(mesh), active_(false), dCells_(nullptr), rowLen_(0), flushSteps_(4096),
        dBuf_(nullptr), slot_(0), headerDone_(false), solid_(nullptr)
    {
        if (!runTime.controlDict().found("fastProbes")) return;
        const dictionary& d = runTime.controlDict().subDict("fastProbes");
        const wordList names(d.lookup("fields"));
        const List<point> locs(d.lookup("locations"));
        flushSteps_ = d.lookupOrDefault<label>("flushSteps", 4096);
        for (label i = 0; i < locs.size(); ++i)
        {
            label c = mesh.findCell(locs[i]);
            if (c < 0)
            {
                // findCell's tet decomposition misses points in badly shaped cells (it warns
                // "No base point for face ..."); accept the nearest cell centre if the point is
                // within that cell's size, otherwise the point is outside the mesh.
                const label cn = mesh.findNearestCell(locs[i]);
                if (cn >= 0)
                {
                    const scalar h = Foam::cbrt(mesh.cellVolumes()[cn]);
                    const scalar d = mag(mesh.cellCentres()[cn] - locs[i]);
                    if (d <= h)
                    {
                        Info<< "fastProbes: location " << locs[i] << " not found by findCell;"
                            << " using nearest cell " << cn << " (centre " << d << " m away,"
                            << " cell size " << h << " m)" << endl;
                        c = cn;
                    }
                }
            }
            if (c < 0)
            {
                WarningIn("fastProbes") << "location " << locs[i]
                    << " is in no cell - skipped" << endl;
                continue;
            }
            locs_.push_back(locs[i]);
            cells_.push_back(c);
        }
        for (label k = 0; k < names.size() && k < 8; ++k)
        {
            int nc = 0;
            fieldPtr(names[k], nc);
            if (nc == 0)
            {
                WarningIn("fastProbes") << "field " << names[k]
                    << " is not a registered volScalarField/volVectorField - skipped" << endl;
                continue;
            }
            fieldNames_.push_back(names[k]);
            comps_.push_back(nc);
        }
        if (locs_.empty() || fieldNames_.empty()) return;
        for (size_t k = 0; k < comps_.size(); ++k) rowLen_ += comps_[k]*int(locs_.size());
        cudaMalloc((void**)&dCells_, cells_.size()*sizeof(label));
        cudaMemcpy(dCells_, cells_.data(), cells_.size()*sizeof(label), cudaMemcpyHostToDevice);
        cudaMalloc((void**)&dBuf_, size_t(flushSteps_)*rowLen_*sizeof(double));
        hBuf_.resize(size_t(flushSteps_)*rowLen_);
        times_.reserve(flushSteps_);
        dir_ = (runTime.path()/"postProcessing"/"fastProbes"/runTime.timeName());
        active_ = true;
        Info<< "fastProbes: " << label(locs_.size()) << " of " << locs.size()
            << " locations found, fields";
        for (size_t k = 0; k < fieldNames_.size(); ++k) Info<< " " << fieldNames_[k];
        Info<< "; flush every " << flushSteps_ << " steps -> " << dir_.c_str() << endl;
    }

    ~fastProbes()
    {
        flush();
        if (dCells_) cudaFree(dCells_);
        if (dBuf_) cudaFree(dBuf_);
    }

    bool active() const { return active_; }

    //- samples taken while a probe cell is inside the impermeable bullet are written as NaN
    void setSolid(const unsigned char* s) { solid_ = s; }

    //- sample the current fields at time t (call after the step's boundary values)
    void sample(const scalar t)
    {
        if (!active_) return;
        fastProbeArgs a;
        a.nF = int(fieldNames_.size());
        int off = 0;
        for (int k = 0; k < a.nF; ++k)
        {
            int nc = 0;
            a.f[k] = fieldPtr(fieldNames_[k], nc);
            a.comps[k] = comps_[k];
            a.off[k] = off;
            off += comps_[k]*int(locs_.size());
        }
        const int n = rowLen_;
        fastProbeGatherKernel<<<(n + 127)/128, 128>>>
        (
            int(locs_.size()), rowLen_, dCells_, a, dBuf_ + size_t(slot_)*rowLen_, solid_
        );
        times_.push_back(t);
        if (++slot_ == flushSteps_) flush();
    }

    //- copy the buffered rows to the host and append them to the files
    void flush()
    {
        if (!active_ || slot_ == 0) return;
        if (!headerDone_) writeHeaders();
        cudaMemcpy(hBuf_.data(), dBuf_, size_t(slot_)*rowLen_*sizeof(double), cudaMemcpyDeviceToHost);
        const int nP = int(locs_.size());
        int off = 0;
        for (size_t k = 0; k < fieldNames_.size(); ++k)
        {
            std::ofstream os((dir_ + "/" + fieldNames_[k]).c_str(), std::ios::app);
            os << std::setprecision(12);
            for (int s = 0; s < slot_; ++s)
            {
                const double* row = hBuf_.data() + size_t(s)*rowLen_ + off;
                os << std::setw(16) << times_[s];
                for (int i = 0; i < nP; ++i)
                {
                    if (comps_[k] == 1)
                    {
                        os << std::setw(20) << row[i];
                    }
                    else
                    {
                        os << "    (" << row[3*i] << " " << row[3*i+1] << " " << row[3*i+2] << ")";
                    }
                }
                os << "\n";
            }
            off += comps_[k]*nP;
        }
        slot_ = 0;
        times_.clear();
    }
};

} // End namespace Foam

#endif
