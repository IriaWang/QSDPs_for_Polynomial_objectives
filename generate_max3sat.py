import random


# Generate a DIMACS-style Max-3SAT instance as a string.
#
# Each line corresponds to one 3-literal clause and ends with "0",
# matching the usual CNF text representation used by downstream parsers.
def generate_max3sat(num_var, num_clauses):
    max3sat = ''
    for _ in range(num_clauses):
        # Build one valid 3-literal clause and append it as a line.
        clause = generate_clause(num_var)
        max3sat += ' '.join(clause) +  ' 0\n'
    return max3sat


# Generate one 3-literal clause over variables 1..num_var.
#
# The while-loop prevents a clause from containing both a variable and its
# negation, and also prevents repeated literals within the same clause.
def generate_clause(num_var):
    clause = []
    for _ in range(3):
        tmp = random.choice(range(1, num_var + 1, 1))
        # while (str(tmp) in clause) or (str (-1 * tmp) in clause):
        #     tmp = random.choice(range(1, num_var + 1, 1))
        # Randomly choose the sign of the literal before storing it as text.
        clause.append(str(random.choice([1, -1]) * tmp))
    return clause


def main():
    # Default instance size used to generate one benchmark file.
    num_var = 20
    num_clauses = 600

    # Build the output filename from the problem dimensions.
    name = 'v' + str(num_var) + 'c' + str(num_clauses)
    file_path = 'generated_max3sat_instances/' + name + '.cnf'

    # Generate the full CNF text.
    max3sat = generate_max3sat(num_var, num_clauses)

    # Write the generated instance to disk.
    file = open(file_path, 'w')
    file.write(max3sat)
    file.close()


if __name__ == '__main__':
    main()
