import numpy as np
import sympy as sp
from SumOfSquares import poly_opt_prob


# Parse a list of CNF clause strings into a dense integer array with shape
# (num_clauses, 3).
#
# Each row stores the three literals from one Max-3SAT clause. The trailing "0"
# used in DIMACS files is ignored because only the first three entries are read.
def parse_max3sat(cnf):
    max3sat = np.zeros((len(cnf),3), dtype = int)
    for i in range(len(cnf)):
        temp = cnf[i].strip().split(' ')
        max3sat[i][0] = temp[0]
        max3sat[i][1] = temp[1]
        max3sat[i][2] = temp[2]
    return max3sat


# Determine the largest variable index appearing in the instance.
def get_max(max3sat):
    m = 0
    for r in max3sat:
        temp = max(abs(r))
        if temp > m:
            m = temp
    return m


# Run the classical SOS / SDP baseline for a Max-3SAT instance.
#
# The code constructs the polynomial objective from the clause expansion, solves
# the relaxation with SumOfSquares + MOSEK, and then applies a randomized
# rounding procedure based on sampled moment matrices.
def run_sdp(max3sat, num_samples):

    # UPPER BOUND
    n = get_max(max3sat)

    # Decision variables y_0, ..., y_(n-1) take values in {-1, +1} in the exact
    # problem, enforced here through the equality constraints x^2 - 1 = 0.
    y = [sp.Symbol('y_'+str(i)) for i in range(n)]
    t = sp.Symbol('t')

    # Build the Max-3SAT objective by summing the polynomial value of each clause.
    obj_func = 0
    for r in max3sat:
        i, j, k = np.abs(r[0]), np.abs(r[1]), np.abs(r[2])
        i_sign, j_sign, k_sign = np.sign(r[0]), np.sign(r[1]), np.sign(r[2])
        obj_func += (1 + i_sign*y[i-1]) / 8 + (1 + j_sign*y[j-1]) / 8 + (1 + k_sign*y[k-1]) / 8
        obj_func += (1 - i_sign*j_sign*y[i-1]*y[j-1]) / 8 + (1 - i_sign*k_sign*y[i-1]*y[k-1]) / 8 + (1 - j_sign*k_sign*y[j-1]*y[k-1]) / 8
        obj_func += (1 + i_sign*j_sign*k_sign*y[i-1]*y[j-1]*y[k-1]) / 8

    # Solve the SOS relaxation. The negative sign turns the maximization problem
    # into the minimization form expected by poly_opt_prob.
    prob, const_p = poly_opt_prob(y, - obj_func, eqs = [x**2 - 1 for x in y])
    prob.solve(solver = 'mosek')

    # ROUNDING

    def sample_M_entries():
        # Sample one random direction and use it to query moment information from
        # the relaxation. The returned entries are reshaped into an n x n matrix
        # before eigendecomposition.
        v = np.random.normal(size=n)
        v = v/np.linalg.norm(v)
        p = np.dot(v,y)**2

        return [m*p for m in np.outer(y,y).reshape(len(y)**2,)]

    def round_top_eig(M):
        # Recover a vector solution by taking the top eigenvector of the sampled
        # moment matrix.
        M = np.reshape(M,(n,n))
        v = np.linalg.eigh(M)[1][:,-1]
        return v / np.linalg.norm(v)

    rounded_vals = []
    for _ in range(num_samples):
        # Evaluate the sampled moment expressions under the solved SOS model.
        moments = [float(const_p.pexpect(e)) for e in sample_M_entries()]
        sol = round_top_eig(moments)
        rounded_sol = np.sign(sol)

        # Substitute the rounded assignment into the symbolic Max-3SAT objective.
        assignment = {}
        for i in range(n):
            assignment[y[i-1]] = rounded_sol[i-1]

        rounded_vals.append(obj_func.evalf(subs=assignment))

    return prob.value, rounded_vals


# Read the raw CNF file into a list of clause strings.
def read_max3sat(f_name):
    f = open(f_name)
    max3sat = ''
    lines = f.readlines()
    for line in lines:
        max3sat += line
    return max3sat.split('\n')



def main():
    # Generate Max-3SAT benchmark names and solve them with the SOS baseline.
    # num_clauses = [80, 100, 120, 140, 160, 180]
    num_clauses = [80]
    for num in num_clauses:
        for i in range(5):
            problem_name = 'v20c'+str(num)+'-'+str(i+1)
            file_name = 'generated_max3sat_instances/'+problem_name+'.cnf'

            max3sat = read_max3sat(file_name)
            max3sat = parse_max3sat(max3sat)

            print(problem_name)
            sdp_val, rounded_vals = run_sdp(max3sat, 5)
            print('SDP upper bound: ', - sdp_val)
            print('Best bisection found: ', rounded_vals)

if __name__ == '__main__':
    main()
