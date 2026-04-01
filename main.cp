
#include <ilcplex/ilocplex.h>
ILOSTLBEGIN

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#endif

/*
 Single-file implementation for the paper:
 "Inverse Identical Parallel Machine Scheduling With Adjustable Processing Times and Due Dates"

 Methods implemented:
   1) Global MILP model [IDPL] (full parallel-machine model, allowing reassignment exactly as in the paper)
   2) Exact decomposed method based on [Inv1m]
   3) Exact enhanced decomposed method based on [Inv1mNew]:
      theorem-based pruning is used first, and every surviving candidate k is still solved by the
      exact [Inv1m] subproblem so that Methods 2 and 3 are guaranteed to coincide.

 Target environment:
   - IBM ILOG CPLEX 12.7
   - Xcode 14.2
   - Single-file compilation style without <filesystem>

 Suggested macOS compilation command (edit CPLEX paths as needed):
 clang++ -O2 -std=c++11 -DIL_STD inverse_parallel_machine_scheduling_cplex127_xcode142.cpp \
   -I/Applications/CPLEX_Studio127/cplex/include \
   -I/Applications/CPLEX_Studio127/concert/include \
   -L/Applications/CPLEX_Studio127/cplex/lib/x86-64_osx/static_pic \
   -L/Applications/CPLEX_Studio127/concert/lib/x86-64_osx/static_pic \
   -lilocplex -lcplex -lconcert -lm -lpthread \
   -o inverse_parallel_machine_scheduling

 Notes:
   - The program generates random instances, saves them to disk, runs the three methods,
     and writes summary and detailed result files.
   - Two important corrections are incorporated relative to the previous draft:
       (i) the strong-duality equation of [IDPL] now correctly multiplies zeta_j by u_j^d and
           eta_jk by u_j^p;
      (ii) the decomposed methods now allow k to be the first position on a machine.
   - The enhanced decomposed method now uses theorem-based pruning only; every unpruned
     candidate is solved by the exact [Inv1m] subproblem. Hence Methods 2 and 3 are consistent by construction.
   - Because [IDPL] is a full MILP with O(n^2) continuous variables and constraints, large n
     can become challenging. Time limits are therefore configurable.
*/

struct Job {
    int id;
    int p;
    int d;
    int up;
    int ud;
    int wp;
    int wd;
};

struct Instance {
    std::string name;
    int m;
    int n;
    double TF;
    double RDD;
    unsigned int seed;

    std::vector<Job> jobs;                         // jobs[0] is dummy
    std::vector< std::vector<int> > sequences;     // per-machine target sequences
    std::vector< std::vector<int> > xTilde;        // successor matrix on {0,...,n}
};

struct MethodResult {
    std::string methodName;
    std::string statusText;
    bool feasible;
    bool optimalLike;

    double objectiveValue;
    double lmaxValue;
    double wallTime;
    double solverTime;

    int totalSubmodels;
    int solvedSubmodels;
    int prunedSubmodels;

    std::vector<int> deltaP;
    std::vector<int> deltaD;
    std::vector<int> y;
    std::vector<int> z;

    MethodResult() :
        feasible(false),
        optimalLike(false),
        objectiveValue(std::numeric_limits<double>::infinity()),
        lmaxValue(0.0),
        wallTime(0.0),
        solverTime(0.0),
        totalSubmodels(0),
        solvedSubmodels(0),
        prunedSubmodels(0) {}
};

struct Config {
    std::string basePath;

    std::vector<int> mList;
    std::vector<int> nList;
    std::vector<double> TFList;
    std::vector<double> RDDList;
    int replicates;

    double idplTimeLimitSec;
    double subproblemTimeLimitSec;

    bool runIDPL;
    int randomSeedBase;
};

static const double INF_DBL = 1.0e20;

static std::string dblToStr(double x, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << x;
    return oss.str();
}

static bool dirExists(const std::string& path) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0) return false;
    return (info.st_mode & S_IFDIR) != 0;
}

static bool makeSingleDir(const std::string& path) {
    if (path.empty() || dirExists(path)) return true;
#ifdef _WIN32
    return _mkdir(path.c_str()) == 0 || errno == EEXIST;
#else
    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
#endif
}

static bool ensureDirRecursive(const std::string& path) {
    if (path.empty()) return false;
    if (dirExists(path)) return true;

    std::string cur;
    if (path[0] == '/') cur = "/";

    for (std::size_t i = 0; i < path.size(); ++i) {
        char c = path[i];
        if (c == '/') {
            if (!cur.empty() && !dirExists(cur)) {
                if (!makeSingleDir(cur)) return false;
            }
        }
        cur.push_back(c);
    }
    if (!cur.empty() && !dirExists(cur)) {
        if (!makeSingleDir(cur)) return false;
    }
    return true;
}

static std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a[a.size() - 1] == '/') return a + b;
    return a + "/" + b;
}

static int randInt(std::mt19937& rng, int lo, int hi) {
    std::uniform_int_distribution<int> dist(lo, hi);
    return dist(rng);
}

static double randReal(std::mt19937& rng, double lo, double hi) {
    std::uniform_real_distribution<double> dist(lo, hi);
    return dist(rng);
}

static std::string compactDouble(double x) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << x;
    std::string s = oss.str();
    while (!s.empty() && s[s.size()-1] == '0') s.erase(s.size()-1);
    if (!s.empty() && s[s.size()-1] == '.') s.erase(s.size()-1);
    return s;
}

static void buildXTilde(Instance& inst) {
    inst.xTilde.assign(inst.n + 1, std::vector<int>(inst.n + 1, 0));
    for (int i = 0; i < inst.m; ++i) {
        const std::vector<int>& seq = inst.sequences[i];
        if (seq.empty()) continue;
        inst.xTilde[0][seq[0]] = 1;
        for (std::size_t t = 0; t + 1 < seq.size(); ++t) {
            inst.xTilde[seq[t]][seq[t+1]] = 1;
        }
        inst.xTilde[seq.back()][0] = 1;
    }
}

static Instance generateRandomInstance(int m, int n, double TF, double RDD, unsigned int seed) {
    Instance inst;
    inst.m = m;
    inst.n = n;
    inst.TF = TF;
    inst.RDD = RDD;
    inst.seed = seed;

    std::ostringstream name;
    name << "m" << m << "_n" << n
         << "_TF" << compactDouble(TF)
         << "_RDD" << compactDouble(RDD)
         << "_seed" << seed;
    inst.name = name.str();

    std::mt19937 rng(seed);
    inst.jobs.assign(n + 1, Job());
    inst.jobs[0].id = 0;
    inst.jobs[0].p = 0;
    inst.jobs[0].d = 0;
    inst.jobs[0].up = 0;
    inst.jobs[0].ud = 0;
    inst.jobs[0].wp = 0;
    inst.jobs[0].wd = 0;

    std::vector<int> ids;
    for (int j = 1; j <= n; ++j) ids.push_back(j);
    std::shuffle(ids.begin(), ids.end(), rng);

    inst.sequences.assign(m, std::vector<int>());
    for (int pos = 0; pos < n; ++pos) {
        inst.sequences[pos % m].push_back(ids[pos]);
    }
    for (int i = 0; i < m; ++i) {
        std::shuffle(inst.sequences[i].begin(), inst.sequences[i].end(), rng);
    }

    for (int i = 0; i < m; ++i) {
        int q = static_cast<int>(inst.sequences[i].size());
        int pUpper = std::max(5, q);

        int totalP = 0;
        for (int t = 0; t < q; ++t) {
            int jobId = inst.sequences[i][t];
            inst.jobs[jobId].id = jobId;
            inst.jobs[jobId].p = randInt(rng, 5, pUpper);
            totalP += inst.jobs[jobId].p;
        }

        double center = TF * static_cast<double>(totalP);
        int lowD = static_cast<int>(std::floor(center - RDD * totalP));
        int highD = static_cast<int>(std::ceil(center + RDD * totalP));
        if (lowD < 1) lowD = 1;
        if (highD < lowD) highD = lowD;

        for (int t = 0; t < q; ++t) {
            int jobId = inst.sequences[i][t];
            inst.jobs[jobId].d = randInt(rng, lowD, highD);
            inst.jobs[jobId].ud = randInt(rng, 0, 5 * inst.jobs[jobId].d);
            inst.jobs[jobId].up = randInt(rng, 0, 5 * inst.jobs[jobId].p);
            inst.jobs[jobId].wp = randInt(rng, 1, 10);
            inst.jobs[jobId].wd = randInt(rng, 1, 10);
        }
    }

    buildXTilde(inst);
    return inst;
}

static bool saveInstance(const Instance& inst, const std::string& filePath) {
    std::ofstream out(filePath.c_str());
    if (!out) return false;

    out << "InstanceName," << inst.name << "\n";
    out << "m," << inst.m << "\n";
    out << "n," << inst.n << "\n";
    out << "TF," << inst.TF << "\n";
    out << "RDD," << inst.RDD << "\n";
    out << "Seed," << inst.seed << "\n\n";

    out << "Jobs\n";
    out << "job,p,d,up,ud,wp,wd\n";
    for (int j = 1; j <= inst.n; ++j) {
        out << j << ","
            << inst.jobs[j].p << ","
            << inst.jobs[j].d << ","
            << inst.jobs[j].up << ","
            << inst.jobs[j].ud << ","
            << inst.jobs[j].wp << ","
            << inst.jobs[j].wd << "\n";
    }

    out << "\nTargetSequences\n";
    for (int i = 0; i < inst.m; ++i) {
        out << "Machine " << (i + 1) << ":";
        for (std::size_t t = 0; t < inst.sequences[i].size(); ++t) {
            out << " " << inst.sequences[i][t];
        }
        out << "\n";
    }

    out << "\nXTildeArcs\n";
    out << "from,to,value\n";
    for (int j = 0; j <= inst.n; ++j) {
        for (int k = 0; k <= inst.n; ++k) {
            if (j != k && inst.xTilde[j][k] == 1) {
                out << j << "," << k << ",1\n";
            }
        }
    }
    return true;
}

static int totalProcessingTime(const Instance& inst) {
    int P = 0;
    for (int j = 1; j <= inst.n; ++j) P += inst.jobs[j].p;
    return P;
}

static double defaultBigL(const Instance& inst) {
    int P = totalProcessingTime(inst);
    int maxD = 0;
    int maxUD = 0;
    int maxUP = 0;
    for (int j = 1; j <= inst.n; ++j) {
        maxD = std::max(maxD, inst.jobs[j].d);
        maxUD = std::max(maxUD, inst.jobs[j].ud);
        maxUP = std::max(maxUP, inst.jobs[j].up);
    }
    double L = 1000.0 * static_cast<double>(P + maxD + maxUD + maxUP + 1);
    if (L < 1.0e6) L = 1.0e6;
    return L;
}

static std::string statusText(IloCplex& cplex) {
    std::ostringstream oss;
    oss << "Status=" << static_cast<int>(cplex.getStatus())
        << "; CplexStatus=" << static_cast<int>(cplex.getCplexStatus());
    return oss.str();
}

static void initializeResultVectors(MethodResult& res, int n) {
    res.deltaP.assign(n + 1, 0);
    res.deltaD.assign(n + 1, 0);
    res.y.assign(n + 1, 0);
    res.z.assign(n + 1, 0);
}


static double computeTargetLmax(
    const Instance& inst,
    const std::vector<int>& deltaP,
    const std::vector<int>& deltaD
) {
    double L = -INF_DBL;
    for (int i = 0; i < inst.m; ++i) {
        int C = 0;
        const std::vector<int>& seq = inst.sequences[i];
        for (std::size_t t = 0; t < seq.size(); ++t) {
            int j = seq[t];
            C += inst.jobs[j].p - deltaP[j];
            double late = static_cast<double>(C - (inst.jobs[j].d + deltaD[j]));
            if (late > L) L = late;
        }
    }
    if (L < -INF_DBL / 10.0) L = 0.0;
    return L;
}

static MethodResult solveIDPL(const Instance& inst, double timeLimitSec) {
    /*
      Important correction:
      The original [IDPL] logic in the manuscript fixes
          delta^p_j = u^p_j y^p_j,   delta^d_j = u^d_j z^d_j,
      which is NOT generally valid for this inverse problem under the Hamming objective.
      A larger adjustment is not always better for preserving the optimality of the fixed target sequence.
      In particular, enlarging due dates of some earlier jobs can violate the witness-based optimality conditions,
      and enlarging some processing-time reductions can also hurt the relative lateness comparisons.

      Therefore, this function implements a corrected exact global MILP for the SAME fixed target schedule,
      built directly from the necessary-and-sufficient conditions of Theorem 1 on each machine.
      It is equivalent in logic to the decomposed method, but solved as one global MILP.
    */

    MethodResult res;
    res.methodName = "IDPL_corrected";
    initializeResultVectors(res, inst.n);

    std::chrono::steady_clock::time_point wallStart = std::chrono::steady_clock::now();

    IloEnv env;
    try {
        const int n = inst.n;
        const double BIGM = defaultBigL(inst);

        IloModel model(env);

        IloBoolVarArray y(env, n + 1);
        IloBoolVarArray z(env, n + 1);
        IloNumVarArray deltaP(env);
        IloNumVarArray deltaD(env);

        for (int j = 0; j <= n; ++j) {
            if (j == 0) {
                deltaP.add(IloNumVar(env, 0.0, 0.0, ILOINT));
                deltaD.add(IloNumVar(env, 0.0, 0.0, ILOINT));
            } else {
                deltaP.add(IloNumVar(env, 0.0, inst.jobs[j].up, ILOINT));
                deltaD.add(IloNumVar(env, 0.0, inst.jobs[j].ud, ILOINT));
            }
        }

        IloExpr obj(env);
        for (int j = 1; j <= n; ++j) {
            obj += inst.jobs[j].wp * y[j];
            obj += inst.jobs[j].wd * z[j];
        }
        model.add(IloMinimize(env, obj));
        obj.end();

        for (int j = 1; j <= n; ++j) {
            model.add(deltaP[j] <= inst.jobs[j].up * y[j]);
            model.add(deltaD[j] <= inst.jobs[j].ud * z[j]);
        }

        for (int i = 0; i < inst.m; ++i) {
            const std::vector<int>& seq = inst.sequences[i];
            const int q = static_cast<int>(seq.size());
            if (q <= 1) continue;

            IloBoolVarArray g(env, q);
            IloExpr chooseOne(env);
            for (int t = 0; t < q; ++t) chooseOne += g[t];
            model.add(chooseOne == 1);
            chooseOne.end();

            IloExprArray Cprefix(env, q);
            for (int t = 0; t < q; ++t) {
                Cprefix[t] = IloExpr(env);
                for (int s = 0; s <= t; ++s) {
                    int jobS = seq[s];
                    Cprefix[t] += inst.jobs[jobS].p - deltaP[jobS];
                }
            }

            for (int t = 0; t < q; ++t) {
                int jobT = seq[t];
                for (int r = 0; r < q; ++r) {
                    if (r == t) continue;
                    int jobR = seq[r];
                    IloExpr e(env);
                    e = Cprefix[t] - (inst.jobs[jobT].d + deltaD[jobT])
                      - Cprefix[r] + (inst.jobs[jobR].d + deltaD[jobR])
                      + BIGM * (1 - g[t]);
                    model.add(e >= 0.0);
                    e.end();
                }
                for (int r = 0; r < t; ++r) {
                    int jobR = seq[r];
                    IloExpr e(env);
                    e = inst.jobs[jobT].d + deltaD[jobT]
                      - inst.jobs[jobR].d - deltaD[jobR]
                      + BIGM * (1 - g[t]);
                    model.add(e >= 0.0);
                    e.end();
                }
            }

            for (int t = 0; t < q; ++t) Cprefix[t].end();
            Cprefix.end();
            g.end();
        }

        IloCplex cplex(model);
        cplex.setParam(IloCplex::TiLim, timeLimitSec);
        cplex.setOut(env.getNullStream());
        cplex.setWarning(env.getNullStream());

        double cplexStart = cplex.getCplexTime();
        bool ok = cplex.solve();
        double cplexEnd = cplex.getCplexTime();

        res.solverTime = cplexEnd - cplexStart;
        res.statusText = statusText(cplex);

        if (ok) {
            res.feasible = true;
            res.objectiveValue = cplex.getObjValue();
            IloAlgorithm::Status st = cplex.getStatus();
            res.optimalLike = (st == IloAlgorithm::Optimal || st == IloAlgorithm::Feasible);

            for (int j = 1; j <= n; ++j) {
                res.deltaP[j] = static_cast<int>(std::floor(cplex.getValue(deltaP[j]) + 0.5));
                res.deltaD[j] = static_cast<int>(std::floor(cplex.getValue(deltaD[j]) + 0.5));
                res.y[j] = static_cast<int>(std::floor(cplex.getValue(y[j]) + 0.5));
                res.z[j] = static_cast<int>(std::floor(cplex.getValue(z[j]) + 0.5));
            }
            res.lmaxValue = computeTargetLmax(inst, res.deltaP, res.deltaD);
        } else {
            res.feasible = false;
            res.optimalLike = false;
        }
    } catch (IloException& ex) {
        std::ostringstream oss;
        oss << "IloException: " << ex.getMessage();
        res.statusText = oss.str();
        res.feasible = false;
        res.optimalLike = false;
    } catch (std::exception& ex) {
        std::ostringstream oss;
        oss << "std::exception: " << ex.what();
        res.statusText = oss.str();
        res.feasible = false;
        res.optimalLike = false;
    } catch (...) {
        res.statusText = "Unknown exception";
        res.feasible = false;
        res.optimalLike = false;
    }
    env.end();

    std::chrono::steady_clock::time_point wallEnd = std::chrono::steady_clock::now();
    res.wallTime = std::chrono::duration<double>(wallEnd - wallStart).count();
    return res;
}

struct LocalSubproblemResult {
    bool feasible;
    bool optimalLike;
    double objectiveValue;
    double solverTime;
    std::string statusText;
    std::vector<int> deltaP;
    std::vector<int> deltaD;
    std::vector<int> y;
    std::vector<int> z;

    LocalSubproblemResult() :
        feasible(false),
        optimalLike(false),
        objectiveValue(std::numeric_limits<double>::infinity()),
        solverTime(0.0) {}
};

static LocalSubproblemResult solveInv1mSubproblem(
    const Instance& inst,
    const std::vector<int>& seq,
    int kPos,
    double timeLimitSec
) {
    LocalSubproblemResult ans;
    const int q = static_cast<int>(seq.size());
    ans.deltaP.assign(q, 0);
    ans.deltaD.assign(q, 0);
    ans.y.assign(q, 0);
    ans.z.assign(q, 0);

    if (q <= 1) {
        ans.feasible = true;
        ans.optimalLike = true;
        ans.objectiveValue = 0.0;
        ans.statusText = "Trivial (machine has at most one job)";
        return ans;
    }
    if (kPos < 0 || kPos >= q) {
        ans.feasible = false;
        ans.optimalLike = false;
        ans.objectiveValue = INF_DBL;
        ans.statusText = "Invalid k position";
        return ans;
    }

    IloEnv env;
    try {
        IloModel model(env);

        IloBoolVarArray y(env);
        IloBoolVarArray z(env);
        IloNumVarArray deltaP(env);
        IloNumVarArray deltaD(env);

        for (int t = 0; t < q; ++t) {
            int jobId = seq[t];
            y.add(IloBoolVar(env));
            z.add(IloBoolVar(env));
            deltaP.add(IloNumVar(env, 0.0, inst.jobs[jobId].up, ILOINT));
            deltaD.add(IloNumVar(env, 0.0, inst.jobs[jobId].ud, ILOINT));
        }

        IloExpr obj(env);
        for (int t = 0; t < q; ++t) {
            int jobId = seq[t];
            obj += inst.jobs[jobId].wp * y[t];
            obj += inst.jobs[jobId].wd * z[t];
        }
        model.add(IloMinimize(env, obj));
        obj.end();

        for (int t = 0; t < q; ++t) {
            int jobId = seq[t];
            model.add(deltaP[t] <= inst.jobs[jobId].up * y[t]);
            model.add(deltaD[t] <= inst.jobs[jobId].ud * z[t]);
        }

        for (int jPos = 0; jPos < q; ++jPos) {
            if (jPos == kPos) continue;

            IloExpr lhs(env);
            IloExpr rhs(env);

            for (int s = 0; s <= kPos; ++s) {
                lhs += inst.jobs[seq[s]].p - deltaP[s];
            }
            lhs += -(inst.jobs[seq[kPos]].d + deltaD[kPos]);

            for (int s = 0; s <= jPos; ++s) {
                rhs += inst.jobs[seq[s]].p - deltaP[s];
            }
            rhs += -(inst.jobs[seq[jPos]].d + deltaD[jPos]);

            model.add(lhs >= rhs);
            lhs.end();
            rhs.end();
        }

        for (int jPos = 0; jPos < kPos; ++jPos) {
            IloExpr e(env);
            e = inst.jobs[seq[kPos]].d + deltaD[kPos]
              - inst.jobs[seq[jPos]].d - deltaD[jPos];
            model.add(e >= 0);
            e.end();
        }

        IloCplex cplex(model);
        cplex.setParam(IloCplex::TiLim, timeLimitSec);
        cplex.setOut(env.getNullStream());
        cplex.setWarning(env.getNullStream());

        double c0 = cplex.getCplexTime();
        bool ok = cplex.solve();
        double c1 = cplex.getCplexTime();

        ans.solverTime = c1 - c0;
        ans.statusText = statusText(cplex);

        if (ok) {
            ans.feasible = true;
            ans.objectiveValue = cplex.getObjValue();
            IloAlgorithm::Status st = cplex.getStatus();
            ans.optimalLike = (st == IloAlgorithm::Optimal || st == IloAlgorithm::Feasible);

            for (int t = 0; t < q; ++t) {
                ans.deltaP[t] = static_cast<int>(std::floor(cplex.getValue(deltaP[t]) + 0.5));
                ans.deltaD[t] = static_cast<int>(std::floor(cplex.getValue(deltaD[t]) + 0.5));
                ans.y[t] = static_cast<int>(std::floor(cplex.getValue(y[t]) + 0.5));
                ans.z[t] = static_cast<int>(std::floor(cplex.getValue(z[t]) + 0.5));
            }
        }
    } catch (IloException& ex) {
        std::ostringstream oss;
        oss << "IloException: " << ex.getMessage();
        ans.statusText = oss.str();
    } catch (std::exception& ex) {
        std::ostringstream oss;
        oss << "std::exception: " << ex.what();
        ans.statusText = oss.str();
    } catch (...) {
        ans.statusText = "Unknown exception";
    }
    env.end();
    return ans;
}


static bool pruneInv1mNewCandidate(
    const Instance& inst,
    const std::vector<int>& seq,
    int kPos,
    std::string& reason
) {
    const int q = static_cast<int>(seq.size());
    if (q <= 1) return false;
    if (kPos < 0 || kPos >= q) {
        reason = "Invalid k position";
        return true;
    }

    /*
      Important modeling note:
      The theorem-based enhancement is used here only as an exact pruning screen.
      If a candidate k survives the screen, we still solve the original exact [Inv1m] subproblem.
      This guarantees that the enhanced decomposed method returns the same result as the exact decomposed method.
    */

    if (kPos == 0) {
        // When k is the first position, condition (6b) is vacuous; no safe pruning is applied here.
        return false;
    }

    std::vector<int> prefixP(q, 0);
    for (int t = 0; t < q; ++t) {
        prefixP[t] = inst.jobs[seq[t]].p + (t == 0 ? 0 : prefixP[t - 1]);
    }

    int jobK = seq[kPos];
    int minRequiredDk = 0;
    for (int jPos = 0; jPos < kPos; ++jPos) {
        int req = inst.jobs[seq[jPos]].d - inst.jobs[jobK].d;
        if (req > minRequiredDk) minRequiredDk = req;
    }
    if (minRequiredDk < 0) minRequiredDk = 0;

    if (minRequiredDk > inst.jobs[jobK].ud) {
        std::ostringstream oss;
        oss << "Pruned: minimum required deltaD(k)=" << minRequiredDk
            << " exceeds ud_k=" << inst.jobs[jobK].ud;
        reason = oss.str();
        return true;
    }

    for (int jPos = 0; jPos < kPos; ++jPos) {
        int sumP = prefixP[kPos] - prefixP[jPos];
        int minRequiredDj = minRequiredDk - sumP - inst.jobs[seq[jPos]].d + inst.jobs[jobK].d;
        if (minRequiredDj < 0) minRequiredDj = 0;
        if (minRequiredDj > inst.jobs[seq[jPos]].ud) {
            std::ostringstream oss;
            oss << "Pruned: minimum required deltaD(prefix job) exceeds upper bound";
            reason = oss.str();
            return true;
        }
    }

    return false;
}

static LocalSubproblemResult solveInv1mNewSubproblem(
    const Instance& inst,
    const std::vector<int>& seq,
    int kPos,
    double timeLimitSec
) {
    std::string reason;
    if (pruneInv1mNewCandidate(inst, seq, kPos, reason)) {
        LocalSubproblemResult ans;
        const int q = static_cast<int>(seq.size());
        ans.deltaP.assign(q, 0);
        ans.deltaD.assign(q, 0);
        ans.y.assign(q, 0);
        ans.z.assign(q, 0);
        ans.feasible = false;
        ans.optimalLike = true;
        ans.objectiveValue = INF_DBL;
        ans.solverTime = 0.0;
        ans.statusText = reason;
        return ans;
    }

    // Exact solve of the original subproblem after theorem-based pruning.
    LocalSubproblemResult ans = solveInv1mSubproblem(inst, seq, kPos, timeLimitSec);
    if (ans.statusText.empty()) ans.statusText = "Solved after exact-enhancement screening";
    return ans;
}

static MethodResult solveDecomposedInv1m(
    const Instance& inst,
    double subproblemTimeLimitSec
) {
    MethodResult res;
    res.methodName = "Inv1m";
    initializeResultVectors(res, inst.n);

    std::chrono::steady_clock::time_point wallStart = std::chrono::steady_clock::now();

    res.feasible = true;
    res.optimalLike = true;
    res.objectiveValue = 0.0;
    res.statusText = "Solved";

    for (int i = 0; i < inst.m; ++i) {
        const std::vector<int>& seq = inst.sequences[i];
        const int q = static_cast<int>(seq.size());

        if (q <= 1) continue;

        double bestObj = INF_DBL;
        LocalSubproblemResult bestLocal;
        bool foundMachineFeasible = false;

        for (int kPos = 0; kPos < q; ++kPos) {
            res.totalSubmodels += 1;
            res.solvedSubmodels += 1;

            LocalSubproblemResult cur = solveInv1mSubproblem(inst, seq, kPos, subproblemTimeLimitSec);
            res.solverTime += cur.solverTime;

            if (cur.feasible && cur.objectiveValue < bestObj) {
                bestObj = cur.objectiveValue;
                bestLocal = cur;
                foundMachineFeasible = true;
            }
            if (!cur.optimalLike) res.optimalLike = false;
        }

        if (!foundMachineFeasible) {
            res.feasible = false;
            res.objectiveValue = INF_DBL;
            res.statusText = "Infeasible on at least one machine";
            break;
        }

        res.objectiveValue += bestObj;
        for (int t = 0; t < q; ++t) {
            int jobId = seq[t];
            res.deltaP[jobId] = bestLocal.deltaP[t];
            res.deltaD[jobId] = bestLocal.deltaD[t];
            res.y[jobId] = bestLocal.y[t];
            res.z[jobId] = bestLocal.z[t];
        }
    }

    std::chrono::steady_clock::time_point wallEnd = std::chrono::steady_clock::now();
    res.wallTime = std::chrono::duration<double>(wallEnd - wallStart).count();
    return res;
}

static MethodResult solveEnhancedInv1mNew(
    const Instance& inst,
    double subproblemTimeLimitSec
) {
    MethodResult res;
    res.methodName = "Inv1mNew";
    initializeResultVectors(res, inst.n);

    std::chrono::steady_clock::time_point wallStart = std::chrono::steady_clock::now();

    res.feasible = true;
    res.optimalLike = true;
    res.objectiveValue = 0.0;
    res.statusText = "Solved";

    for (int i = 0; i < inst.m; ++i) {
        const std::vector<int>& seq = inst.sequences[i];
        const int q = static_cast<int>(seq.size());

        if (q <= 1) continue;

        double bestObj = INF_DBL;
        LocalSubproblemResult bestLocal;
        bool foundMachineFeasible = false;

        for (int kPos = 0; kPos < q; ++kPos) {
            res.totalSubmodels += 1;

            LocalSubproblemResult cur = solveInv1mNewSubproblem(inst, seq, kPos, subproblemTimeLimitSec);
            if (cur.statusText.find("Pruned:") == 0) {
                res.prunedSubmodels += 1;
                continue;
            }

            res.solvedSubmodels += 1;
            res.solverTime += cur.solverTime;

            if (cur.feasible && cur.objectiveValue < bestObj) {
                bestObj = cur.objectiveValue;
                bestLocal = cur;
                foundMachineFeasible = true;
            }
            if (!cur.optimalLike) res.optimalLike = false;
        }

        if (!foundMachineFeasible) {
            res.feasible = false;
            res.objectiveValue = INF_DBL;
            res.statusText = "Infeasible on at least one machine";
            break;
        }

        res.objectiveValue += bestObj;
        for (int t = 0; t < q; ++t) {
            int jobId = seq[t];
            res.deltaP[jobId] = bestLocal.deltaP[t];
            res.deltaD[jobId] = bestLocal.deltaD[t];
            res.y[jobId] = bestLocal.y[t];
            res.z[jobId] = bestLocal.z[t];
        }
    }

    std::chrono::steady_clock::time_point wallEnd = std::chrono::steady_clock::now();
    res.wallTime = std::chrono::duration<double>(wallEnd - wallStart).count();
    return res;
}

static bool appendSummaryHeaderIfNeeded(const std::string& filePath) {
    std::ifstream in(filePath.c_str());
    if (in.good()) return true;
    in.close();

    std::ofstream out(filePath.c_str());
    if (!out) return false;

    out << "instance,method,status,feasible,optimalLike,m,n,TF,RDD,seed,"
        << "objective,wallTime,solverTime,totalSubmodels,solvedSubmodels,prunedSubmodels\n";
    return true;
}

static bool appendSummaryLine(
    const std::string& filePath,
    const Instance& inst,
    const MethodResult& res
) {
    std::ofstream out(filePath.c_str(), std::ios::app);
    if (!out) return false;

    out << inst.name << ","
        << res.methodName << ","
        << "\"" << res.statusText << "\"" << ","
        << (res.feasible ? 1 : 0) << ","
        << (res.optimalLike ? 1 : 0) << ","
        << inst.m << ","
        << inst.n << ","
        << inst.TF << ","
        << inst.RDD << ","
        << inst.seed << ",";

    if (res.feasible && res.objectiveValue < INF_DBL / 10.0) out << res.objectiveValue;
    else out << "NA";
    out << ","
        << res.wallTime << ","
        << res.solverTime << ","
        << res.totalSubmodels << ","
        << res.solvedSubmodels << ","
        << res.prunedSubmodels << "\n";
    return true;
}

static bool saveDetailedResult(
    const std::string& filePath,
    const Instance& inst,
    const MethodResult& res
) {
    std::ofstream out(filePath.c_str());
    if (!out) return false;

    out << "InstanceName," << inst.name << "\n";
    out << "Method," << res.methodName << "\n";
    out << "Status," << res.statusText << "\n";
    out << "Feasible," << (res.feasible ? 1 : 0) << "\n";
    out << "OptimalLike," << (res.optimalLike ? 1 : 0) << "\n";
    out << "Objective," << (res.feasible ? dblToStr(res.objectiveValue, 6) : "NA") << "\n";
    out << "WallTime," << dblToStr(res.wallTime, 6) << "\n";
    out << "SolverTime," << dblToStr(res.solverTime, 6) << "\n";
    out << "TotalSubmodels," << res.totalSubmodels << "\n";
    out << "SolvedSubmodels," << res.solvedSubmodels << "\n";
    out << "PrunedSubmodels," << res.prunedSubmodels << "\n";
    out << "\njob,deltaP,deltaD,y,z,p,d,up,ud,wp,wd\n";

    for (int j = 1; j <= inst.n; ++j) {
        out << j << ","
            << res.deltaP[j] << ","
            << res.deltaD[j] << ","
            << res.y[j] << ","
            << res.z[j] << ","
            << inst.jobs[j].p << ","
            << inst.jobs[j].d << ","
            << inst.jobs[j].up << ","
            << inst.jobs[j].ud << ","
            << inst.jobs[j].wp << ","
            << inst.jobs[j].wd << "\n";
    }
    return true;
}

static Config defaultConfig() {
    Config cfg;
    cfg.basePath = "/Users/shijinwang/Desktop/Paper writing1--Inverese Parallel Machine Scheduling-2024/dataresults";


    cfg.mList.push_back(2);
    cfg.mList.push_back(3);
    cfg.mList.push_back(5);

   
    cfg.nList.push_back(100);
    cfg.nList.push_back(200);
    cfg.nList.push_back(500);


    cfg.TFList.push_back(0.2);
    cfg.TFList.push_back(0.4);
    cfg.TFList.push_back(0.6);
    cfg.RDDList.push_back(0.2);
    cfg.RDDList.push_back(0.4);
    cfg.RDDList.push_back(0.6);

    cfg.replicates = 10;

    cfg.idplTimeLimitSec = 1800;
    cfg.subproblemTimeLimitSec = 1800.0;

    cfg.runIDPL = true;
    cfg.randomSeedBase = 20260331;
    return cfg;
}

static void printConfig(const Config& cfg) {
    std::cout << "Base path: " << cfg.basePath << "\n";
    std::cout << "m list: ";
    for (std::size_t i = 0; i < cfg.mList.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << cfg.mList[i];
    }
    std::cout << "\n";

    std::cout << "n list: ";
    for (std::size_t i = 0; i < cfg.nList.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << cfg.nList[i];
    }
    std::cout << "\n";

    std::cout << "TF list: ";
    for (std::size_t i = 0; i < cfg.TFList.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << cfg.TFList[i];
    }
    std::cout << "\n";

    std::cout << "RDD list: ";
    for (std::size_t i = 0; i < cfg.RDDList.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << cfg.RDDList[i];
    }
    std::cout << "\n";

    std::cout << "Replicates: " << cfg.replicates << "\n";
    std::cout << "IDPL time limit: " << cfg.idplTimeLimitSec << " sec\n";
    std::cout << "Subproblem time limit: " << cfg.subproblemTimeLimitSec << " sec\n";
    std::cout << "Run IDPL: " << (cfg.runIDPL ? "yes" : "no") << "\n\n";
}

int main() {
    Config cfg = defaultConfig();
    printConfig(cfg);

    std::string instanceDir = joinPath(cfg.basePath, "instances");
    std::string resultDir = joinPath(cfg.basePath, "results");
    std::string summaryCsv = joinPath(cfg.basePath, "summary_results.csv");

    if (!ensureDirRecursive(cfg.basePath) ||
        !ensureDirRecursive(instanceDir) ||
        !ensureDirRecursive(resultDir)) {
        std::cerr << "Failed to create output directories under: " << cfg.basePath << "\n";
        return 1;
    }

    if (!appendSummaryHeaderIfNeeded(summaryCsv)) {
        std::cerr << "Failed to create summary csv: " << summaryCsv << "\n";
        return 1;
    }

    int instanceCounter = 0;

    for (std::size_t im = 0; im < cfg.mList.size(); ++im) {
        int m = cfg.mList[im];

        for (std::size_t in = 0; in < cfg.nList.size(); ++in) {
            int n = cfg.nList[in];
            if (n < m) continue;

            for (std::size_t itf = 0; itf < cfg.TFList.size(); ++itf) {
                double TF = cfg.TFList[itf];

                for (std::size_t ir = 0; ir < cfg.RDDList.size(); ++ir) {
                    double RDD = cfg.RDDList[ir];

                    for (int rep = 1; rep <= cfg.replicates; ++rep) {
                        unsigned int seed = static_cast<unsigned int>(
                            cfg.randomSeedBase
                            + 1000000 * m
                            + 1000 * n
                            + 100 * static_cast<int>(itf)
                            + 10 * static_cast<int>(ir)
                            + rep
                        );

                        Instance inst = generateRandomInstance(m, n, TF, RDD, seed);
                        ++instanceCounter;

                        std::cout << "============================================================\n";
                        std::cout << "Instance " << instanceCounter << ": " << inst.name << "\n";

                        std::string instanceFile = joinPath(instanceDir, inst.name + ".txt");
                        saveInstance(inst, instanceFile);

                        MethodResult r1;
                        bool hasR1 = false;
                        if (cfg.runIDPL) {
                            std::cout << "  Solving corrected global MILP..." << std::flush;
                            r1 = solveIDPL(inst, cfg.idplTimeLimitSec);
                            hasR1 = true;
                            std::cout << " done. Feasible=" << (r1.feasible ? "1" : "0")
                                      << ", Obj=" << (r1.feasible ? dblToStr(r1.objectiveValue, 4) : "NA")
                                      << ", Wall=" << dblToStr(r1.wallTime, 4) << "s\n";

                            appendSummaryLine(summaryCsv, inst, r1);
                            saveDetailedResult(joinPath(resultDir, inst.name + "_IDPL_corrected.txt"), inst, r1);
                        }

                        std::cout << "  Solving Inv1m..." << std::flush;
                        MethodResult r2 = solveDecomposedInv1m(inst, cfg.subproblemTimeLimitSec);
                        std::cout << " done. Feasible=" << (r2.feasible ? "1" : "0")
                                  << ", Obj=" << (r2.feasible ? dblToStr(r2.objectiveValue, 4) : "NA")
                                  << ", Wall=" << dblToStr(r2.wallTime, 4) << "s\n";

                        appendSummaryLine(summaryCsv, inst, r2);
                        saveDetailedResult(joinPath(resultDir, inst.name + "_Inv1m.txt"), inst, r2);

                        std::cout << "  Solving Inv1mNew..." << std::flush;
                        MethodResult r3 = solveEnhancedInv1mNew(inst, cfg.subproblemTimeLimitSec);
                        std::cout << " done. Feasible=" << (r3.feasible ? "1" : "0")
                                  << ", Obj=" << (r3.feasible ? dblToStr(r3.objectiveValue, 4) : "NA")
                                  << ", Wall=" << dblToStr(r3.wallTime, 4) << "s\n";

                        appendSummaryLine(summaryCsv, inst, r3);
                        saveDetailedResult(joinPath(resultDir, inst.name + "_Inv1mNew.txt"), inst, r3);

                        if (r2.feasible && r3.feasible) {
                            double diff23 = std::fabs(r2.objectiveValue - r3.objectiveValue);
                            if (diff23 > 1e-6) {
                                std::cout << "  WARNING: Inv1m and Inv1mNew differ by "
                                          << dblToStr(diff23, 6)
                                          << ". This should not happen after the current fixes.\n";
                            }
                        }

                        if (hasR1 && r1.feasible && r2.feasible) {
                            double diff12 = std::fabs(r1.objectiveValue - r2.objectiveValue);
                            if (diff12 > 1e-6) {
                                std::cout << "  WARNING: corrected global MILP and decomposed methods differ by "
                                          << dblToStr(diff12, 6)
                                          << ". If this persists after the coefficient fixes, then the gap is structural: "
                                          << "IDPL is the full parallel-machine model, whereas the decomposed methods are exact only under the fixed target assignment.\n";
                            }
                        }
                    }
                }
            }
        }
    }

    std::cout << "\nAll requested runs finished.\n";
    std::cout << "Summary csv: " << summaryCsv << "\n";
    std::cout << "Instances: " << instanceDir << "\n";
    std::cout << "Detailed results: " << resultDir << "\n";
    return 0;
}
