"""Parse a single unambiguous nonnegative count in digit, English or Chinese form."""
from decimal import Decimal
import re
import unicodedata

_EN_SMALL="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS=dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(),range(20,100,10)))
_ONES={word:i for i,word in enumerate(_EN_SMALL)}
_WORDS=sorted([*_ONES,*_TENS,"hundred","thousand"],key=len,reverse=True)
_EN_NUMBER=r"\b(?:"+"|".join(_WORDS)+r")\b"
_ZH_DIGITS=dict(zip("零一二三四五六七八九",range(10)), 两=2,〇=0)
_ZH_UNITS={"十":10,"百":100,"千":1000,"万":10000}
_CLOCK=re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:[.]\d+)?\b")
_TIME=re.compile(r"(?<!\w)\d+(?:\.\d+)?\s*(?:milliseconds?|seconds?|secs?|ms\b|s\b|秒钟|秒)",re.I)
_DIGIT=re.compile(r"(?<![\w.])\+?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])|(?<=[\u3400-\u9fff])\d+(?:\.\d+)?")
_ZH=re.compile(r"[零〇一二两三四五六七八九十百千万]+")
_EN=re.compile(rf"{_EN_NUMBER}(?:[ -]+(?:and[ ]+)?{_EN_NUMBER})*",re.I)


def _english(text):
    words=text.lower().replace("-"," ").split()
    result=part=0
    last=None
    for word in words:
        if word=="and":continue
        if word in _ONES:
            if last in ("small","ones") or (last=="tens" and _ONES[word]>=10):return None
            part+=_ONES[word];last="ones"
        elif word in _TENS:
            if last in ("tens","ones"):return None
            part+=_TENS[word];last="tens"
        elif word=="hundred":
            if not 1<=part<=9 or last!="ones":return None
            part*=100;last="hundred"
        elif word=="thousand":
            if not part or result:return None
            result=part*1000;part=0;last="thousand"
    return result+part


def _chinese(text):
    if not any(c in _ZH_UNITS for c in text):
        return int("".join(str(_ZH_DIGITS[c]) for c in text))
    total=part=0;digit=None;previous=10000
    for char in text:
        if char in _ZH_DIGITS:
            if digit not in (None,0):return None
            digit=_ZH_DIGITS[char]
        else:
            power=_ZH_UNITS[char]
            if power==10000:
                total+=(part+(digit or 0))*power;part=0;previous=10000
            elif power>=previous:return None
            else:
                part+=(1 if digit is None else digit)*power;previous=power
            digit=None
    return total+part+(digit or 0)


def parse_count(raw):
    """Extract an unambiguous, nonnegative count independently of the labels."""
    if not isinstance(raw,str) or not raw.strip():return None
    text=unicodedata.normalize("NFKC",raw).casefold().replace("−","-")
    text=_TIME.sub(" ",_CLOCK.sub(" ",text))
    if re.search(r"(?:-\s*\d|\b(?:minus|negative)\b|负\s*[0-9零一二两三四五六七八九十]|"
                 r"\d\s*[/~–—]\s*\d|\d\s*%|\b(?:between|either|or)\b|或者|至多|至少)",text):
        return None
    explicit=re.findall(r"(?:\b(?:total(?:\s+count)?|final\s+(?:count|answer)|count)\s*(?:is|of|=|:)\s*|"
                        r"(?:共计|总数为|总计|合计)\s*)"
                        r"(\d+(?:,\d{3})*(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+|"+_EN.pattern+r")",text)
    if explicit and len(set(explicit))==1:
        text=explicit[0]
    numbers=[]
    for m in _DIGIT.finditer(text):
        value=Decimal(m[0].replace(",",""))
        if value!=value.to_integral_value():return None
        numbers.append(int(value))
    for m in _EN.finditer(text):
        value=_english(m[0])
        if value is None:return None
        numbers.append(value)
    for m in _ZH.finditer(text):
        if m.start() and text[m.start()-1] in "第负":return None
        if m[0]=="一" and text[m.end():].startswith(("共","直","起","次又")):continue
        value=_chinese(m[0])
        if value is None:return None
        numbers.append(value)
    return numbers[0] if numbers and len(set(numbers))==1 else None
