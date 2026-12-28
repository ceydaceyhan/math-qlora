"""Bütün betiklerin ortak kullandığı parçalar: dosya okuma, istem kurma,
model çıktısından yanıtı ayıklama ve iki yanıtı SymPy ile karşılaştırma."""
import json
import re
from pathlib import Path

import sympy
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
OUT_DIR = LOG_DIR / "eval"  # her ölçümün ham çıktıları (jsonl), ayarları (meta.json) ve summary.csv
DATASET = "unsloth/OpenMathReasoning-mini"

# Eğitimde, Ollama'daki Modelfile'da ve değerlendirmede AYNI sistem cümlesi kullanılır.
SYSTEM = "Solve the problem in short steps. End with one line: 'Answer: <result>'."


# ---------- dosya okuma ----------

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------- istem ----------

def bank_context(items):
    """Getirmeli koşul: çözülmüş benzer problemler, numaralı."""
    parts = [f"[{i + 1}] Problem: {x['problem']}\nSolution: {x['solution']}" for i, x in enumerate(items)]
    return "Here are solved problems that may help.\n\n" + "\n\n".join(parts)


def user_prompt(problem, context=""):
    if context:
        return f"{context}\n\nNow solve this problem.\n{problem}"
    return problem


# ---------- yanıtı ayıklama ----------

def _braced(text, start):
    """text[start] bir '{' ise eşleşen '}' konumuna kadar olan içeriği ve bitiş konumunu döndürür."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return None, start


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    inner, _ = _braced(text, j)
    return inner


_ANSWER_RE = re.compile(r"\banswer\b[^\n:]{0,20}:[ \t]*(.*)", re.I)


def extract_answer_with_source(text):
    """Model çıktısından son yanıtı ve nereden alındığını döndürür.
    İki aday var. Son 'Answer:' satırı ve son \\boxed{...}. Metinde hangisi daha sonra
    geliyorsa önce o denenir, okunamazsa öteki. Kalın yazı işaretleri (**) önceden silinir.
    Dönüş (yanıt, kaynak). Kaynak "answer_line", "boxed" ya da hiçbir şey bulunmazsa None."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = text.replace("**", "").replace("__", "")
    candidates = []
    found = list(_ANSWER_RE.finditer(text))
    if found:
        m = found[-1]
        tail = m.group(1).strip()
        # Aynı satırda ikinci bir "Answer:" varsa ("Final Answer: Answer: 6") sonuncusundan sonrasını al
        tail = re.sub(r"^.*\banswer\b[^:]{0,20}:\s*", "", tail, flags=re.I)
        if not tail or re.fullmatch(r"\$+|\\\[|\\\(", tail):
            # "Final Answer:" satırının altında ayrı satırda gelen yanıt
            tail = " ".join(text[m.end():].strip().splitlines()[:3]).strip()
        boxed = last_boxed(tail)
        candidates.append((m.start(), "answer_line", boxed if boxed is not None else tail))
    i = text.rfind("\\boxed")
    boxed = last_boxed(text)
    if boxed is not None:
        candidates.append((i, "boxed", boxed))
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: -x[0])
    for _, source, value in candidates:
        if to_number(value, lenient=True) is not None:
            return value, source
    return candidates[0][2], candidates[0][1]


def extract_answer(text):
    """Model çıktısından son yanıtı alır. Ayrıntı için extract_answer_with_source."""
    return extract_answer_with_source(text)[0]


def split_solution(generated):
    """Veri setindeki çözümden <think> ... </think> düşünme izini atar, yazılı çözümü döndürür."""
    if "</think>" not in generated:
        return None
    return generated.split("</think>")[-1].strip()


# ---------- yanıtı sayıya çevirme ----------

_ALLOWED_NAMES = {"sqrt", "pi", "oo"}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def clean_answer(s):
    """Yanıt metnini sadeleştirir: matematik ayraçlarını, \\boxed kabuğunu, 'x =' önekini atar."""
    s = (s or "").strip()
    boxed = last_boxed(s)
    if boxed is not None:
        s = boxed
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\:|\\ |~", "", s)
    s = re.sub(r"^(\\\(|\\\[|\$+)\s*|\s*(\\\)|\\\]|\$+)$", "", s).strip()
    s = s.rstrip(".").strip()
    m = re.match(r"^[A-Za-z](?:_\{?\w+\}?)?\s*=\s*(.+)$", s)  # "n = 1", "x=14"
    if m:
        s = m.group(1).strip()
    return s


def _latex_to_plain(s):
    """Sık görülen LaTeX kalıplarını düz ifadeye çevirir. Çeviremezse None döndürür."""
    for _ in range(20):  # iç içe \frac ve \sqrt için tekrar tekrar aç
        m = re.search(r"\\frac\s*\{", s)
        if m:
            a, end = _braced(s, m.end() - 1)
            if a is None or end >= len(s) or s[end] != "{":
                return None
            b, end2 = _braced(s, end)
            if b is None:
                return None
            s = f"{s[:m.start()]}(({a})/({b})){s[end2:]}"
            continue
        m = re.search(r"\\frac\s*(\d)\s*(\d)", s)  # \frac12
        if m:
            s = f"{s[:m.start()]}(({m.group(1)})/({m.group(2)})){s[m.end():]}"
            continue
        m = re.search(r"\\sqrt\s*\[([^\]]+)\]\s*\{", s)
        if m:
            x, end = _braced(s, m.end() - 1)
            if x is None:
                return None
            s = f"{s[:m.start()]}(({x})**(1/({m.group(1)}))){s[end:]}"
            continue
        m = re.search(r"\\sqrt\s*\{", s)
        if m:
            x, end = _braced(s, m.end() - 1)
            if x is None:
                return None
            s = f"{s[:m.start()]}sqrt({x}){s[end:]}"
            continue
        m = re.search(r"\\sqrt\s*(\d+)", s)  # \sqrt2
        if m:
            s = f"{s[:m.start()]}sqrt({m.group(1)}){s[m.end():]}"
            continue
        m = re.search(r"\^\s*\{", s)
        if m:
            x, end = _braced(s, m.end() - 1)
            if x is None:
                return None
            s = f"{s[:m.start()]}**({x}){s[end:]}"
            continue
        break
    s = s.replace("\\pi", " pi ").replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\infty", " oo ").replace("{", "(").replace("}", ")")
    s = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", s)  # 1,000 -> 1000
    return None if "\\" in s else s.strip()


_MATH_WORDS = {"pi", "sqrt", "oo", "infty"}


def _text_block(m):
    """\\text{...} içinde sayı varsa içini bırakır, yoksa birim sayıp üssüyle birlikte siler."""
    return m.group(2) + (m.group(3) or "") if re.search(r"\d", m.group(2)) else " "


def normalize_prediction(s):
    """Modelin yazdığı yanıttaki süsleri temizler. YALNIZCA model çıktısına uygulanır.
    Veri hazırlamada kullanılmaz, böylece veri bölmeleri bu fonksiyon değişse de aynı kalır.
    Kutulu yanıtın içini alır, matematik ayraçlarını, Unicode işaretleri, birimleri,
    dereceyi, yüzdeyi, 'yaklaşık' kısmını ve 'The answer is' gibi öncül sözleri atar."""
    s = (s or "").strip()
    boxed = last_boxed(s)
    if boxed is not None:
        s = boxed
    s = re.split(r"\\approx|≈|\\quad", s)[0]
    s = s.replace("\\$", "").replace("{,}", "")
    s = re.sub(r"\$|\\\(|\\\)|\\\[|\\\]", " ", s)
    s = (s.replace("−", "-").replace("–", "-").replace("×", "*").replace("·", "*")
         .replace("π", "\\pi ").replace("∞", "\\infty "))
    s = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"\\sqrt{\1}", s).replace("√", "sqrt")
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|°|\\degree", "", s)
    s = re.sub(r"\\?%", "", s)
    s = re.sub(r"\\(text|mathrm|textbf|textit|mbox)\s*\{([^{}]*)\}(\s*\^\s*\{?\s*\d\s*\}?)?", _text_block, s)
    s = s.strip().rstrip(".").strip()
    m = re.match(r"^[A-Za-z][A-Za-z0-9 ,'()]*?\b(?:is|equals)\s*:?\s*(.+)$", s, flags=re.I)  # "The value of x is 14"
    if m:
        s = m.group(1).strip()
    s = re.sub(r"^=\s*", "", s)
    # "relative minimum at x = 1", "f(1) = 3" -> son eşittirin sağı. İki değer veriliyorsa ("x = 1 or x = 2") dokunma.
    if "=" in s and not re.search(r"\b(or|and)\b|,|;", s):
        s = s.rsplit("=", 1)[1].strip()
    elif s.count("=") == 1 and not re.search(r"\b(or|and)\b|;", s):
        # "relative minimum at x = 1, no relative maxima" -> 1. Virgülden sonrası sayı içermiyorsa açıklamadır.
        # "x = 1, 2" ya da "x = 1, y = 2" gibi iki değer veren yanıtlara dokunulmaz.
        value, _, rest = s.split("=", 1)[1].partition(",")
        if rest and not re.search(r"\d", rest):
            s = value.strip()
    m = re.match(r"^(.*?)\s*\(([A-Za-z ]+)\)$", s)  # "14 (cm)"
    if m and m.group(1) and not set(m.group(2).lower().split()) & _MATH_WORDS:
        s = m.group(1)
    m = re.match(r"^(.*?[\d\)\}])\s+([A-Za-z][A-Za-z ]*(?:\^\{?\d\}?)?)$", s)  # "14 cm", "60 degrees"
    if m and not set(re.sub(r"\^.*", "", m.group(2)).lower().split()) & _MATH_WORDS:
        s = m.group(1)
    return s.strip()


def to_number(s, lenient=False):
    """Yanıt metnini SymPy sayısına çevirir. Sayı değilse ya da okunamıyorsa None döndürür.
    lenient=True model çıktısı içindir, önce normalize_prediction uygulanır.
    Güvenlik: model çıktısı güvenilmez metindir, o yüzden yalnızca izinli karakterler ve
    sqrt, pi, oo adları kabul edilir, aşırı büyük üsler reddedilir."""
    if lenient:
        s = normalize_prediction(s)
    s = _latex_to_plain(clean_answer(s))
    if not s or len(s) > 80:
        return None
    if not re.fullmatch(r"[0-9a-z+\-*/^().\s]+", s):
        return None
    if any(w not in _ALLOWED_NAMES for w in re.findall(r"[a-z]+", s)):
        return None
    plain = s.replace("^", "**")
    if plain.count("**") > 2 or re.search(r"\*\*\s*\(?\s*-?\d{4,}", plain):
        return None
    try:
        expr = parse_expr(s, transformations=_TRANSFORMS,
                          local_dict={"sqrt": sympy.sqrt, "pi": sympy.pi, "oo": sympy.oo})
    except Exception:
        return None
    if not getattr(expr, "is_number", False) or expr.has(sympy.nan, sympy.zoo, sympy.I):
        return None
    return expr


def equivalent(pred, gold, lenient=False):
    """Modelin yanıtı doğru yanıtla aynı mı? 1/2 ile 0.5, 2*sqrt(3) ile sqrt(12) aynı sayılır.
    lenient=True ise modelin yanıtına normalize_prediction uygulanır. Doğru yanıt hep katı okunur."""
    p, g = to_number(pred, lenient=lenient), to_number(gold)
    if p is None or g is None:
        return False
    if p.is_infinite or g.is_infinite:
        return p == g
    try:
        diff = abs(complex(sympy.N(p - g, 30)))
        scale = max(1.0, abs(complex(sympy.N(g, 30))))
        tol = 1e-6 * scale
        # Doğru yanıt yuvarlanmış bir ondalıksa ("0.0003" gibi tablodan okunmuş olasılıklar),
        # modelin yanıtı aynı basamağa yuvarlandığında tutuyorsa doğru sayılır. Yalnızca model yanıtı için.
        m = re.fullmatch(r"\s*-?\d*\.(\d{3,})\s*", gold or "") if lenient else None
        if m:
            tol = max(tol, 0.5 * 10 ** -len(m.group(1)))
        return diff <= tol
    except Exception:
        return False
