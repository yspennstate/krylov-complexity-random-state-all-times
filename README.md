# The Krylov complexity of a random state at all times

Paper: [krylov-complexity-random-state-all-times.pdf](krylov-complexity-random-state-all-times.pdf)

The paper (`krylov-complexity-random-state-all-times.pdf`, source `krylov-complexity-random-state-all-times.tex` and `body_*.tex`) by Yitzchak Shmalo, with the programs
behind its figures and numbers.

## Running

Python 3 with numpy, scipy and matplotlib. Seeds are fixed in the programs. Each program in `onelaw/` writes the output kept in the `.out` file of the same name.

| run | from | makes |
|---|---|---|
| `python figs.py <numbers>`, `figs_more.py`, `figs_gww.py` | this folder | the figures in `figs/` |
| `python onelaw/lim_exact.py` | this folder | the limit values of the tables, from the solver in `onelaw/detlaw.py` |
| `python onelaw/peak_certificate.py`, `onelaw/certificate_all.py`, `onelaw/unit_certify.py` | this folder | the computer assisted steps of the peak theorems |

Some of the certificate runs take hours. Run `circle.py` from inside `onelaw/`.
