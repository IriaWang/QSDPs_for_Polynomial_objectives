import numpy as np
import math
import torch
import tlquantum as tlq
import itertools
import scipy as sp

# Parse a DIMACS-like Max-3SAT instance into the coefficient objects used by the
# variational solver.
#
# Returned objects:
# - W_plus: constant offset in the objective
# - W_minus1: matrix encoding degree-2 terms
# - W_minus2: sparse matrix encoding degree-4 terms through the lifted product
#   state construction
# - vertices: list of variables that appear in the instance, used later to build
#   the population-balancing regularizer
#
# The construction mirrors the paper's Max-3SAT polynomial objective, where the
# clause contribution is decomposed into constant, quadratic, and quartic terms.
def parse_max3sat(filepath, num_var):
    f = open(filepath)
    cnf = f.readlines()
    num_clauses = len(cnf)

    # Number of qubits needed to basis-encode up to num_var variables.
    num_qubits = math.ceil(math.log2(num_var))

    # Constant 7/8 contribution per 3SAT clause.
    W_plus = (7.0/8.0) * num_clauses

    # Degree-2 and degree-4 coefficient containers.
    W_minus1 = np.zeros((2**num_qubits, 2**num_qubits))
    W_minus2 = sp.sparse.csc_matrix((2**(2*num_qubits), 2**(2*num_qubits)))
    vertices = []

    for clause in cnf:
        # Example clause line: "1 -3 7 0"
        r = [int(i) for i in clause.strip().split(' ')]
        vertices = vertices + [np.abs(r[0]), np.abs(r[1]), np.abs(r[2])]

        i, j, k = np.abs(r[0]), np.abs(r[1]), np.abs(r[2])
        i_sign, j_sign, k_sign = np.sign(r[0]), np.sign(r[1]), np.sign(r[2])

        # Accumulate the degree-2 terms from the clause expansion.
        W_minus1[0][i] -= i_sign
        W_minus1[0][j] -= j_sign
        W_minus1[0][k] -= k_sign
        W_minus1[i][j] += i_sign * j_sign
        W_minus1[i][k] += i_sign * k_sign
        W_minus1[j][k] += j_sign * k_sign

        # Accumulate the lifted degree-4 term. The flattened index
        # k * (2**num_qubits) + i corresponds to one pair in the product basis.
        W_minus2[k * (2**num_qubits) + i, j] -= i_sign * j_sign * k_sign

    # Every non-constant term in the clause expansion carries a factor of 1/8.
    W_minus1 = W_minus1/8
    W_minus2 = W_minus2/8

    return W_plus, W_minus1, W_minus2, vertices


# Run the HTAAC-QSDP-style Max-3SAT solver described in the paper.
#
# Inputs:
# - problem: tuple produced by parse_max3sat
# - num_vars: number of encoded logical variables, including the auxiliary one
# - hyperparams: (alpha, coeff_base, reg, gate_rep, lr, num_epochs, reps)
#
# Outputs are epoch-by-epoch logs of loss, rounded objective values, and
# unrounded objective values across repeated random initializations.
def htaacqsos(problem, num_vars, hyperparams):
    W_plus, W_minus1, W_minus2, vertices = problem
    W_plus = torch.tensor(W_plus)
    alpha, coeff_base, reg, gate_rep, lr, num_epochs, reps = hyperparams
    num_qubits = math.ceil(math.log2(num_vars))

    # Build the trivial input state |0...0> as a tensor-train state, then
    # contract it into the representation expected by the TensorLy-Quantum
    # circuit object.
    state = tlq.spins_to_tt_state([0 for _ in range(num_qubits)], device='cpu', dtype=torch.complex64)
    state = tlq.qubits_contract(state, 1)

    # Count how often each variable appears in the clauses. This is used to
    # construct the diagonal population-balancing regularizer described in the
    # accompanying paper.
    bins = torch.bincount(torch.tensor(vertices))
    bins[0] = num_vars
    max_bins = torch.max(bins)
    V = torch.zeros((2**num_qubits, 2**num_qubits))
    for i in range(2**num_qubits):
        if i < num_vars:
            V[i,i] = (-(max_bins-bins[i])/reg)
        else:
            # Penalize padded basis states that do not correspond to real
            # problem variables.
            V[i,i] = (-max_bins/reg)
    V = torch.matrix_exp(1j*alpha*V)

    # Build Pauli-Z observables up to weight 2. These are the truncated
    # approximate amplitude constraints.
    pauli_z = torch.tensor([[1,0],[0,-1]])
    identity = torch.tensor([[1,0],[0,1]])
    pauli_obs = []
    for i in range(1,3):
        for gate_indices in list(itertools.combinations(list(range(num_qubits)),i)):
            op = torch.tensor(1., dtype=torch.complex64)
            for ind in range(num_qubits):
                if ind in gate_indices:
                    op = torch.kron(op, pauli_z)
                else:
                    op = torch.kron(op, identity)
            pauli_obs.append(op)

    # Scale the constraint penalty coefficient by alpha and the number of Pauli
    # observables so the effective regularization stays comparable as n changes.
    coeff = coeff_base*alpha/len(pauli_obs)

    # Build the objective unitaries used in the Hadamard-test-inspired loss.
    U1 = torch.tensor(sp.linalg.expm(1j*alpha*W_minus1), dtype=torch.complex64)
    W_minus1 = torch.tensor(W_minus1, dtype=torch.float32)

    # Degree-4 objective evaluated on the doubled register.
    U2 = torch.from_numpy(sp.sparse.linalg.expm(1j*alpha*W_minus2).toarray()).to(torch.complex64)

    # Keep a sparse version of W_minus2 for objective evaluation after the
    # unitary has been constructed.
    crow_indices = torch.LongTensor(W_minus2.indptr)
    col_indices = torch.LongTensor(W_minus2.indices)
    values = torch.tensor(W_minus2.data)
    size = torch.Size(W_minus2.shape)
    W_minus2 = torch.sparse_csc_tensor(crow_indices, col_indices, values, size, dtype=torch.float32)

    # Storage for metrics across repetitions and epochs.
    all_loss = torch.zeros((reps, num_epochs))
    all_rounded_sol = torch.zeros((reps, num_epochs))
    all_unrounded_sol = torch.zeros((reps, num_epochs))

    for rep in range(reps):
        # Build one hardware-efficient ansatz repetition pattern: single-qubit
        # gates interleaved with CZ layers on alternating pairs.
        CZ0 = tlq.BinaryGatesUnitary(num_qubits, 1, tlq.cz(dtype=torch.complex64), 0)
        CZ1 = tlq.BinaryGatesUnitary(num_qubits, 1, tlq.cz(dtype=torch.complex64), 1)
        unitaries = []
        for _ in range(gate_rep):
            unitaries += [tlq.UnaryGatesUnitary(num_qubits, 1, dtype=torch.complex64), CZ0, tlq.UnaryGatesUnitary(num_qubits, 1, dtype=torch.complex64), CZ1]

        circuit = tlq.TTCircuit(unitaries, 1, 5)

        # Optimize circuit parameters with Adam.
        opt = torch.optim.Adam(circuit.parameters(), lr=lr, amsgrad=True)

        for epoch in range(num_epochs):
            # One-copy state and two-copy product state used for degree-2 and
            # degree-4 objective terms respectively.
            output_state = circuit.to_ket(state).to(torch.complex64)
            output_state2 = torch.kron(output_state, output_state)

            # Evaluate the approximate amplitude constraints.
            constraints = torch.zeros((len(pauli_obs),))
            for i in range(len(pauli_obs)):
                constraints[i] = torch.real(torch.matmul(torch.transpose(output_state, 0, 1), torch.matmul(pauli_obs[i], output_state)))

            constraints = torch.sum(constraints**2)

            # Objective proxy based on the imaginary part of the lifted unitaries.
            loss_proper = torch.imag(torch.matmul(torch.transpose(output_state, 0, 1), torch.matmul(U1, output_state)))
            loss_proper += 2**num_qubits*torch.imag(torch.matmul(torch.transpose(output_state2, 0, 1), torch.matmul(U2, output_state2)))
            all_loss[rep, epoch] = loss_proper.detach().data
            # loss_proper += torch.imag(torch.matmul(torch.transpose(output_state, 0, 1), torch.matmul(V, output_state)))

            # Final training loss = objective proxy + constraint penalty.
            loss = loss_proper + coeff*constraints

            with torch.no_grad():
                # Rounded solution: take the sign of the real amplitudes and
                # plug the resulting discrete assignment back into the original
                # objective decomposition.
                rounded_out = torch.sign(torch.real(output_state))
                rounded_out2 = torch.kron(rounded_out, rounded_out)
                rounded_obj = W_plus - torch.matmul(torch.transpose(rounded_out, 0, 1), torch.matmul(W_minus1, rounded_out)) - torch.matmul(torch.transpose(rounded_out2, 0, 1), torch.matmul(W_minus2, rounded_out2))

                # Unrounded solution: evaluate the objective directly on the real
                # amplitudes, including the normalization factors from the lifted
                # formulation.
                out = torch.real(output_state)
                out2 = torch.kron(out, out)
                unrounded_obj = W_plus - torch.matmul(torch.transpose(out, 0, 1), torch.matmul(W_minus1, out)) * 2**num_qubits - torch.matmul(torch.transpose(out2, 0, 1), torch.matmul(W_minus2, out2)) * 2**(2*num_qubits)

                all_unrounded_sol[rep, epoch] = unrounded_obj.detach().data
                all_rounded_sol[rep, epoch] = rounded_obj.detach().data

            # Standard gradient-based update step.
            loss.backward()
            opt.step()
            opt.zero_grad()

    return all_loss, all_rounded_sol, all_unrounded_sol



def main():

    # Build the list of small random benchmark instances used for the 20-variable
    # experiments.
    problem_names = []
    num_clauses = [80, 100, 120, 140, 160, 180]
    for num in num_clauses:
        for i in range(5):
            problem_names.append('v20c'+str(num)+'-'+str(i+1))

    # Larger benchmark instances from the MaxSAT evaluation can be substituted
    # by uncommenting the block below.
    # problem_names = ['s3v110c1100-1',
    #                  's3v110c1100-2',
    #                  's3v110c1100-3',
    #                  's3v110c1100-4',
    #                  's3v110c1100-5',
    #                  's3v110c1200-1',
    #                  's3v110c1200-2',
    #                  's3v110c1200-3',
    #                  's3v110c1200-4',
    #                  's3v110c1200-5',
    #                  's3v110c1300-1',
    #                  's3v110c1300-2',
    #                  's3v110c1300-3',
    #                  's3v110c1300-4',
    #                  's3v110c1300-5'
    #                  ]

    for problem_name in problem_names:
        problem_file = 'generated_max3sat_instances/' + problem_name + '.cnf'
        problem_size = 20

        # problem_size + 1 includes the auxiliary variable used in the paper's
        # even-degree polynomial formulation.
        problem = parse_max3sat(problem_file, problem_size + 1)

        # hyperparams = (alpha, coeff_base, reg, gate_rep, lr, num_epochs, reps)
        hyperparams = (0.01, 300, 10.0, 100, 0.01, 100, 20)
        all_loss, all_rounded_sol, all_unrounded_sol = htaacqsos(problem, problem_size + 1, hyperparams)

        # Save the full training traces for later analysis.
        torch.save(all_loss, 'data/' + problem_name + '_all_loss_corrected' + str(hyperparams) + '.pt')
        torch.save(all_rounded_sol, 'data/' + problem_name + '_all_rounded_sol_corrected' + str(hyperparams) + '.pt')
        torch.save(all_unrounded_sol, 'data/' + problem_name + '_all_unrounded_sol_corrected' + str(hyperparams) + '.pt')

if __name__ == '__main__':
    main()
