"""1. hafta: taze test kümesi. Kendi kalıplarımızdan rastgele sayılarla 50 problem üretir.
Her yanıt SymPy ile hesaplanır, yani yapısı gereği doğrudur ve hiçbir modelin eğitim verisinde olamaz.

  python src/make_fresh.py            ->  data/questions_fresh.jsonl
"""
import math
import random

import sympy as sp

import common as c

x = sp.Symbol("x")


def poly(rng, deg, lo=-5, hi=5):
    coeffs = [rng.choice([k for k in range(lo, hi + 1) if k]) for _ in range(deg + 1)]
    return sum(k * x ** i for i, k in enumerate(coeffs))


def t_linear(r):
    a, b, d = r.randint(2, 9), r.choice([k for k in range(-20, 21) if k]), r.randint(-30, 30)
    return f"Solve for $x$: ${a}x + ({b}) = {d}$.", sp.Rational(d - b, a)


def t_vieta_sum(r):
    p, q = r.randint(-9, 9), r.randint(-9, 9)
    e = sp.expand((x - p) * (x - q))
    return f"Find the sum of the roots of ${sp.latex(e)} = 0$.", p + q


def t_vieta_squares(r):
    p, q = r.randint(-8, 8), r.randint(-8, 8)
    e = sp.expand((x - p) * (x - q))
    return f"If $a$ and $b$ are the roots of ${sp.latex(e)} = 0$, find $a^2 + b^2$.", p * p + q * q


def t_gcd(r):
    g, a, b = r.randint(6, 40), r.randint(2, 30), r.randint(2, 30)
    return f"Find the greatest common divisor of {g * a} and {g * b}.", math.gcd(g * a, g * b)


def t_lcm(r):
    a, b = r.randint(12, 90), r.randint(12, 90)
    return f"Find the least common multiple of {a} and {b}.", math.lcm(a, b)


def t_powmod(r):
    a, b, m = r.randint(2, 9), r.randint(20, 90), r.choice([7, 11, 13, 17, 19])
    return f"Find the remainder when ${a}^{{{b}}}$ is divided by {m}.", pow(a, b, m)


def t_divisors(r):
    n = r.choice([2, 3, 5]) ** r.randint(1, 4) * r.choice([3, 7, 11]) ** r.randint(1, 3) * r.choice([1, 2, 13])
    return f"How many positive divisors does {n} have?", sp.divisor_count(n)


def t_binom(r):
    n = r.randint(8, 16)
    k = r.randint(2, 5)
    return f"In how many ways can a committee of {k} people be chosen from {n} people?", sp.binomial(n, k)


def t_arith(r):
    a, d, n = r.randint(-10, 20), r.randint(2, 9), r.randint(12, 40)
    return (f"An arithmetic sequence has first term {a} and common difference {d}. "
            f"Find the sum of its first {n} terms."), sp.Rational(n, 2) * (2 * a + (n - 1) * d)


def t_geom(r):
    a, q, n = r.randint(1, 6), sp.Rational(1, r.randint(2, 4)), r.randint(4, 6)
    return (f"A geometric sequence has first term {a} and common ratio ${sp.latex(q)}$. "
            f"Find the sum of its first {n} terms as a fraction."), a * (1 - q ** n) / (1 - q)


def t_derivative(r):
    p, x0 = poly(r, 3), r.randint(-3, 3)
    return f"Let $f(x) = {sp.latex(p)}$. Find $f'({x0})$.", sp.diff(p, x).subs(x, x0)


def t_integral(r):
    p, a = poly(r, 2), r.randint(-2, 1)
    b = a + r.randint(1, 3)
    return f"Evaluate $\\int_{{{a}}}^{{{b}}} \\left({sp.latex(p)}\\right) dx$.", sp.integrate(p, (x, a, b))


def t_det(r):
    m = sp.Matrix(3, 3, lambda i, j: r.randint(-4, 5))
    return f"Find the determinant of the matrix ${sp.latex(m)}$.", m.det()


def t_dice(r):
    s = r.randint(4, 10)
    ways = sum(1 for i in range(1, 7) for j in range(1, 7) if i + j == s)
    return f"Two fair dice are rolled. What is the probability that the sum is {s}?", sp.Rational(ways, 36)


def t_distance(r):
    x1, y1, x2, y2 = (r.randint(-9, 9) for _ in range(4))
    if (x1, y1) == (x2, y2):
        x2 += 3
    return f"Find the distance between the points $({x1}, {y1})$ and $({x2}, {y2})$.", sp.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def t_triangle(r):
    p = [(r.randint(-8, 8), r.randint(-8, 8)) for _ in range(3)]
    area = sp.Rational(abs(p[0][0] * (p[1][1] - p[2][1]) + p[1][0] * (p[2][1] - p[0][1]) + p[2][0] * (p[0][1] - p[1][1])), 2)
    if area == 0:
        return t_triangle(r)
    return f"Find the area of the triangle with vertices ${p[0]}$, ${p[1]}$ and ${p[2]}$.", area


def t_system(r):
    xs, ys = r.randint(-9, 9), r.randint(-9, 9)
    a, b, d, e = r.randint(1, 6), r.randint(1, 6), r.randint(1, 6), -r.randint(1, 6)
    return (f"If ${a}x + {b}y = {a * xs + b * ys}$ and ${d}x - {-e}y = {d * xs + e * ys}$, "
            f"find the value of $x \\cdot y$."), xs * ys


def t_remainder(r):
    p, a = poly(r, 4), r.randint(-3, 3)
    return f"Find the remainder when ${sp.latex(p)}$ is divided by $x - ({a})$.", p.subs(x, a)


def t_zeros(r):
    n = r.randint(60, 400)
    return f"How many zeros are at the end of ${n}!$?", sum(n // 5 ** k for k in range(1, 6))


def t_diagonals(r):
    n = r.randint(9, 30)
    return f"How many diagonals does a convex polygon with {n} sides have?", n * (n - 3) // 2


def t_digitsum(r):
    n = r.randint(15, 40)
    return f"Find the sum of the digits of $2^{{{n}}}$.", sum(int(d) for d in str(2 ** n))


def t_totient(r):
    n = r.choice([36, 48, 60, 72, 84, 90, 100, 120, 126, 150, 180, 210, 231, 300])
    return f"How many integers from 1 to {n} are relatively prime to {n}?", sp.totient(n)


def t_arrangements(r):
    word = r.choice(["BANANA", "LETTER", "COFFEE", "BALLOON", "SUCCESS", "PEPPER", "LEVEL", "ADDRESS"])
    total = sp.factorial(len(word))
    for ch in set(word):
        total /= sp.factorial(word.count(ch))
    return f"How many distinct arrangements of the letters of the word {word} are there?", total


def t_inclusion(r):
    n, a, b = r.randint(200, 900), r.choice([3, 4, 6]), r.choice([5, 7, 10])
    return (f"How many integers from 1 to {n} are divisible by {a} or by {b}?",
            n // a + n // b - n // math.lcm(a, b))


def t_circle(r):
    a, b = r.randint(-6, 6), r.randint(-6, 6)
    rad2 = r.randint(2, 30)
    e = sp.expand((x - a) ** 2) + sp.expand((sp.Symbol("y") - b) ** 2) - rad2
    return f"Find the area of the circle ${sp.latex(e)} = 0$.", rad2 * sp.pi


TEMPLATES = [t_linear, t_vieta_sum, t_vieta_squares, t_gcd, t_lcm, t_powmod, t_divisors, t_binom, t_arith,
             t_geom, t_derivative, t_integral, t_det, t_dice, t_distance, t_triangle, t_system, t_remainder,
             t_zeros, t_diagonals, t_digitsum, t_totient, t_arrangements, t_inclusion, t_circle]


def generate(per_template=2, seed=2026):
    rng = random.Random(seed)
    rows = []
    for t in TEMPLATES:
        for k in range(per_template):
            problem, answer = t(rng)
            answer = sp.nsimplify(answer)
            text = sp.sstr(answer)
            assert c.equivalent(text, text), f"yanıt okunamıyor: {text}"
            rows.append({"id": f"fresh-{t.__name__[2:]}-{k + 1}", "source": "fresh_template",
                         "template": t.__name__[2:], "problem": problem, "answer": text})
    return rows


if __name__ == "__main__":
    rows = generate()
    c.write_jsonl(c.DATA_DIR / "questions_fresh.jsonl", rows)
    print(f"{len(rows)} problem, {len(TEMPLATES)} kalıp -> data/questions_fresh.jsonl")
    for r in rows[:4]:
        print(" ", r["problem"], "->", r["answer"])
