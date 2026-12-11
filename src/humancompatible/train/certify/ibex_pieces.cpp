// Piecewise checks with Ibex (see ibex.py, which writes the input and reads the output).
//
//   ibex_pieces list SYSTEM.bch PIECES.txt TIMEOUT
//   ibex_pieces tree SYSTEM.bch NODES.txt  TIMEOUT
//   ibex_pieces eval SYSTEM.bch PIECES.txt 0
//
// SYSTEM.bch is a Minibex file with an objective h and, possibly, constraints.
// For a box B and a number L the program asks the optimiser of Ibex (the default
// strategy of IbexOpt, with both precisions on the objective set to zero) for a
// point of B that satisfies the constraints and has h < L.  The status
// INFEASIBLE means that Ibex has proved that there is none, that is, h >= L on
// the feasible part of B.
//
// list: each line of PIECES.txt holds L and then the 2n ends of a box; one line
//       of output for each: status, number of cells, time.
// tree: each line of NODES.txt holds L, the two children (-1 -1 for a leaf) and
//       the box of a node of a bisection tree, the root first.  The tree is
//       searched from the root: a node is accepted when Ibex proves the claim
//       with at most one bisection of its own; otherwise its children are tried,
//       and a leaf is given the whole TIMEOUT.  One line of output for each
//       accepted or failed node: index, status, cells, time.
// eval: for each box of PIECES.txt, the ends of the enclosure of h and the
//       largest upper end of the enclosures of the constraint functions.
#include "ibex.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ibex;

static const char* NAMES[] = {"SUCCESS", "INFEASIBLE", "NO_FEASIBLE_FOUND", "UNBOUNDED_OBJ", "TIME_OUT", "UNREACHED_PREC"};

struct Node { double L; long c0, c1; std::vector<double> ends; };

static IntervalVector box_of(const std::vector<double>& e, int n) {
	IntervalVector b(n);
	for (int j = 0; j < n; j++) b[j] = Interval(e[2 * j], e[2 * j + 1]);
	return b;
}

int main(int argc, char** argv) {
	if (argc < 5) { fprintf(stderr, "usage: ibex_pieces list|tree SYSTEM PIECES TIMEOUT\n"); return 2; }
	std::string mode = argv[1];
	System sys(argv[2]);
	int n = sys.nb_var;
	double timeout = atof(argv[4]);
	DefaultOptimizerConfig config(sys, 0.0, 0.0, 1e-8, false,
			DefaultOptimizerConfig::default_inHC4, false, DefaultOptimizerConfig::default_random_seed,
			Vector(n, 0.0));
	config.set_trace(0);
	Optimizer opt(config);

	std::vector<Node> nodes;
	std::ifstream in(argv[3]);
	std::string line;
	while (std::getline(in, line)) {
		if (line.empty()) continue;
		std::istringstream ss(line);
		std::string tok;
		Node v; v.c0 = v.c1 = -1;
		ss >> tok; v.L = strtod(tok.c_str(), 0);
		if (mode == "tree") { ss >> v.c0 >> v.c1; }
		while (ss >> tok) v.ends.push_back(strtod(tok.c_str(), 0));
		if ((int) v.ends.size() != 2 * n) { fprintf(stderr, "bad line\n"); return 2; }
		nodes.push_back(v);
	}

	if (mode == "eval") {
		// enclosures of the objective and of the constraint functions (each written as c(theta) <= 0) on each box
		for (size_t i = 0; i < nodes.size(); i++) {
			IntervalVector b = box_of(nodes[i].ends, n);
			Interval g = sys.goal->eval(b);
			double worst = NEG_INFINITY;
			if (sys.nb_ctr > 0) {
				IntervalVector c = sys.f_ctrs.eval_vector(b);
				for (int j = 0; j < c.size(); j++) if (c[j].ub() > worst) worst = c[j].ub();
			}
			printf("%.17g %.17g %.17g\n", g.lb(), g.ub(), worst);
		}
	} else if (mode == "list") {
		for (size_t i = 0; i < nodes.size(); i++) {
			opt.timeout = timeout;
			Optimizer::Status st = opt.optimize(box_of(nodes[i].ends, n), nodes[i].L);
			printf("%s %zu %.6g", NAMES[st], opt.get_nb_cells(), opt.get_time());
			if (st != Optimizer::INFEASIBLE && st != Optimizer::TIME_OUT) {  // a point with h < L was found
				printf(" %.17g", opt.get_loup());
				for (int j = 0; j < n; j++) printf(" %.17g", opt.get_loup_point()[j].mid());
			}
			printf("\n");
		}
	} else {
		std::vector<long> stack(1, 0);
		while (!stack.empty()) {
			long v = stack.back(); stack.pop_back();
			bool leaf = nodes[v].c0 < 0;
			IntervalVector b = box_of(nodes[v].ends, n);
			opt.timeout = 1e-9;  // the time is tested after each bisection: at most one is made
			Optimizer::Status st = opt.optimize(b, nodes[v].L);
			size_t cells = opt.get_nb_cells();
			double t = opt.get_time();
			if (st != Optimizer::INFEASIBLE && leaf) {
				opt.timeout = timeout;
				st = opt.optimize(b, nodes[v].L);
				cells = opt.get_nb_cells();
				t += opt.get_time();
			}
			if (st == Optimizer::INFEASIBLE || leaf) printf("%ld %s %zu %.6g\n", v, NAMES[st], cells, t);
			else { stack.push_back(nodes[v].c1); stack.push_back(nodes[v].c0); }
		}
	}
	return 0;
}
