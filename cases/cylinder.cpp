// Laminar vortex shedding behind a circular cylinder (D = 1) at Re = 150 and Mach 0.2, on the O-grid made by
// cases/cylinderMesh.py (far field at r ~ 40 D). Nondimensional free stream rho = 1, c = 1 (p = 1/gamma), so u = Mach.
// Expected (incompressible): Strouhal number St = f D / U = 0.1834 (Williamson 1988 fit), lift amplitude ~ 0.5.
// Usage: python cases/cylinderMesh.py output/cylinder && ./cases/cylinder_gpu
#include "mesh.h"
#include "gas.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <omp.h>

#include "solver.h"
#ifdef USE_GPU
#include "solver_gpu.h"
using SolverType = SolverGPU;
const std::string outDir = "output/cylinder/gpu/";
constexpr const char* hardware = "gpu";
#else
using SolverType = Solver;
const std::string outDir = "output/cylinder/cpu/";
constexpr const char* hardware = "cpu";
#endif

// Read the mesh written by cylinderMesh.py: counts, xy (2 x nNode), tri (3 x nTri),
// boundary edges (2 x nBEdge, domain on the left) and their BcType.
Mesh readMesh(const std::string& filename){
    std::ifstream file(filename, std::ios::binary);
    int counts[3];
    file.read(reinterpret_cast<char*>(counts), sizeof(counts));
    Eigen::Matrix2Xd xy(2, counts[0]);
    Eigen::Matrix3Xi tri(3, counts[1]);
    Eigen::Matrix2Xi bEdge(2, counts[2]);
    Eigen::VectorXi bEdgeType(counts[2]);
    file.read(reinterpret_cast<char*>(xy.data()), xy.size() * sizeof(double));
    file.read(reinterpret_cast<char*>(tri.data()), tri.size() * sizeof(int));
    file.read(reinterpret_cast<char*>(bEdge.data()), bEdge.size() * sizeof(int));
    file.read(reinterpret_cast<char*>(bEdgeType.data()), bEdgeType.size() * sizeof(int));
    return Mesh(xy, tri, bEdge, bEdgeType);
}

int main(){
    std::cout << "OpenMP threads: " << omp_get_max_threads() << "\n";

    std::string meshPrefix = "output/cylinder/";
    Mesh mesh = readMesh(meshPrefix + "cylinder_input_mesh.bin");
    mesh.writeMesh(meshPrefix + "cylinder_mesh.bin");
    std::cout << "nodes: " << mesh.nNode << ", triangles: " << mesh.tri.cols() << "\n";

    double mach = 0.2;
    double Re = 150.0;
    double D = 1.0;
    double uinf = mach;
    double pinf = 1.0 / gas::gamma;
    double mu = 1.0 * uinf * D / Re;

    // Shedding period ~ D / (St U) with St ~ 0.18, about 28 time units. Starting from a small perturbation the
    // shedding needs several periods to grow and saturate.
    double sheddingPeriod = D / (0.18 * uinf);
    double tWarmup = 10.0 * sheddingPeriod;
    double tRecord = 3.0 * sheddingPeriod;
    double frameInterval = 0.25;                // ~110 frames per shedding period

    Params params;
    params.mu = mu;
    params.secondOrder = true;
    params.beta = 1.0/3.0;
    params.useLimiter = false;                  // smooth subsonic flow

    // Uniform flow plus a small cross-stream velocity bump in the near wake: the mesh and the flow are symmetric
    // about y = 0, so without it the shedding would have to grow from round-off.
    Eigen::Vector4d Vinf(1.0, uinf, 0.0, pinf);
    Eigen::Matrix4Xd U0(4, mesh.nNode);
    for(int i = 0; i < mesh.nNode; i++){
        Eigen::Vector4d V = Vinf;
        double x = mesh.xy(0, i);
        double y = mesh.xy(1, i);
        V(2) = 0.1 * uinf * std::exp(-((x - 1.5) * (x - 1.5) + y * y) / 0.25);
        U0.col(i) = prim2cons(V);
    }

    SolverType solver(mesh, params, U0);
    solver.V_inlet = Vinf;
    solver.p_outlet = pinf;

    // dt from the solver's (convective) CFL number, shrunk so that frames land on whole steps. In the wall cells
    // (dr ~ 0.01) the cell Reynolds number c dr / nu_eff is ~4, so viscous terms tighten the real limit; the
    // christmas tree, at a similar cell Reynolds number, ran stably at a reported cfl of 1.6.
    double cflTarget = 1.0;
    double dtTrial = 1e-3;
    int saveEvery = (int)std::ceil(frameInterval / (dtTrial * cflTarget / solver.cfl(dtTrial)));
    solver.params.dt = frameInterval / saveEvery;
    std::cout << "mu = " << mu << ", dt = " << solver.params.dt << ", cfl: " << solver.cfl(solver.params.dt) << "\n";
    std::cout << "shedding period ~ " << sheddingPeriod << ", warm-up to t = " << tWarmup
              << ", record to t = " << tWarmup + tRecord << " (snapshot every " << saveEvery << " steps)" << std::endl;

    // lift and drag coefficients from the wall pressure only (no skin friction); the half-edge normal bNu points
    // out of the domain, i.e. into the cylinder, so sum p bNu is the pressure force on the cylinder
    auto forces = [&](const Eigen::Matrix4Xd& V) -> Eigen::Vector2d {   // concrete type: an Eigen expression would dangle
        Eigen::Vector2d force = Eigen::Vector2d::Zero();
        for(int b = 0; b < mesh.nBFace; b++){
            if(mesh.bType(b) == Wall){
                force += V(3, mesh.bNode(b)) * mesh.bNu.col(b);
            }
        }
        return Eigen::Vector2d(force.y(), force.x()) / (0.5 * uinf * uinf * D);   // (cl, cd), rho = 1
    };

    solver.writeParams(outDir + "cylinder.params");
    std::ofstream forceFile(outDir + "cylinder_forces.txt");
    forceFile << "# t cl cd (pressure part only)\n" << std::setprecision(10);

    // one frame per run() call: forces every frame, snapshots during the recording phase
    auto start = std::chrono::high_resolution_clock::now();
    int frame = 0;
    int snapshot = 0;
    int framesPerPrint = (int)std::round(0.25 * sheddingPeriod / frameInterval);
    while(solver.t < tWarmup + tRecord - 1e-9){
        frame++;
        solver.params.T = frame * frameInterval;
        solver.run(-1);
        Eigen::Matrix4Xd V(4, mesh.nNode);
        solver.primitives(solver.U, V);
        Eigen::Vector2d c = forces(V);
        forceFile << solver.t << " " << c(0) << " " << c(1) << "\n";

        if(solver.t > tWarmup - 1e-9){
            std::ostringstream name;
            name << outDir << "cylinder_" << std::setw(4) << std::setfill('0') << snapshot << ".sol";
            solver.writeSolution(name.str());
            snapshot++;
        }
        if(frame % framesPerPrint == 0){
            double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
            std::cout << "t = " << solver.t << ", cl = " << c(0) << ", cd = " << c(1)
                      << ", max |v|/U = " << V.row(2).cwiseAbs().maxCoeff() / uinf << ", "
                      << hardware << " wall time: " << elapsed << " s" << std::endl;
        }
    }
    double elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
    std::cout << "done at t = " << solver.t << ", " << snapshot << " snapshots, " << hardware
              << " wall time: " << elapsed << " s\n";
}
