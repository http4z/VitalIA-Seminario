# src/chat/orquestador.py
from __future__ import annotations

import os
import json
import re
import unicodedata
import traceback
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable
from functools import lru_cache

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Carga temprana de llama_cpp
_LLAMA_CPP_OK = False
_LLAMA_CPP_ERR = None
try:
    import llama_cpp
    _LLAMA_CPP_OK = True
except Exception as _e:
    _LLAMA_CPP_ERR = f"{type(_e).__name__}: {_e}"

try:
    from VitalIA.src.vitalia_core import DAL, MODELOS_DIR
except Exception:
    from src.vitalia_core import DAL, MODELOS_DIR

FALLBACK_MSG = (
    "No he podido procesar tu consulta ahora mismo.\n"
    "Intenta nuevamente o pregúntame sobre tus porcentajes, alimentación o actividad."
)

def _env_true(name: str, default: bool = False) -> bool:
    val = os.getenv(name, "")
    if not val:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}

CHAT_DEBUG = _env_true("VITALIA_CHAT_DEBUG", False)
SAFE_INIT_DEFAULT = _env_true("VITALIA_LLM_SAFE_INIT", False)

# ----------------------- Localización de modelo -----------------------
def _is_readable_file(p: Path) -> bool:
    try:
        return p.is_file() and os.access(p, os.R_OK)
    except Exception:
        return False

def _pick_best(cands: list[Path]) -> Optional[Path]:
    if not cands:
        return None
    cands_sorted = sorted(
        cands,
        key=lambda p: (("instruct" not in p.name.lower()),
                       ("llama" not in p.name.lower()),
                       p.name.lower())
    )
    return cands_sorted[0]

def _search_gguf_in_dir(d: Path) -> Optional[Path]:
    try:
        if not d.exists():
            return None
        cands = list(d.rglob("*.gguf"))
        return _pick_best(cands)
    except Exception:
        return None

@lru_cache(maxsize=1)
def _find_default_model_path() -> Optional[str]:
    env_val = (os.getenv("VITALIA_LLM_GGUF") or "").strip()
    if env_val:
        p = Path(env_val)
        if _is_readable_file(p) and p.suffix.lower() == ".gguf":
            return str(p.resolve())
        if p.is_dir():
            found = _search_gguf_in_dir(p)
            if found:
                return str(found.resolve())

    try:
        md = MODELOS_DIR
    except Exception:
        md = None
    if md:
        mdp = Path(str(md))
        if _is_readable_file(mdp) and mdp.suffix.lower() == ".gguf":
            return str(mdp.resolve())
        if mdp.is_dir():
            found = _search_gguf_in_dir(mdp)
            if found:
                return str(found.resolve())

    here = Path(__file__).resolve()
    for d in [here.parents[2] / "modelos",
              here.parents[1] / "modelos",
              here.parent / "modelos"]:
        found = _search_gguf_in_dir(d)
        if found:
            return str(found.resolve())
    return None

# ----------------------- Normalización -----------------------
def _normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("\u200b", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ----------------------- Alcance/Intención -----------------------
_ALLOWED_KEYWORDS = {
    "resultado","resultados","porcentaje","probabilidad","riesgo","bajo","medio","alto",
    "explicacion","explica","interpretacion","que significa","situacion","situación","sano","salud",
    "diabetes","diabetica","prediabetes","glucosa","a1c","hba1c","ayunas","fpg",
    "obesidad","sobrepeso","imc","indice de masa","peso",
    "alimentacion","dieta","comida","menu","frutas","verduras","actividad","ejercicio","caminar",
    "sedentarismo","habitos","estilo de vida","plan","ideas","recetas",
    "recomienda","recomendacion","consejo","saludable","mejorar","mejora",
    "municipio","departamento","mspas","prevalencia","tasa","guatemala",
    "como se calculo","modelo","metodologia","datos","priors","explicame","como ves","cómo ves"
}

_RE_IN_SCOPE = re.compile(
    r"(recomend|consej|mejor|saludabl|sano|situaci|como ves|cómo ves|actividad|ejercic|alimentaci|dieta|menu|frut|verdur|"
    r"resultado|riesgo|diabet|obesid|imc|glucos|a1c|ayun|municipi|tasa|prevalenc)",
    re.IGNORECASE
)

def _has_results(ctx: Dict[str, Any]) -> bool:
    res = (ctx or {}).get("results") or {}
    return bool(res.get("p_diabetes") is not None or res.get("p_obesidad") is not None)

def _in_scope(user_text: str, ctx: Dict[str, Any]) -> bool:
    t = _normalize_text(user_text or "")
    if not t:
        return False
    if _has_results(ctx) and re.search(r"(recomend|consej|plan|ideas|mejor|saludabl|sano|situaci|como ves|cómo ves)", t):
        return True
    if any(k in t for k in _ALLOWED_KEYWORDS):
        return True
    if _RE_IN_SCOPE.search(t):
        return True
    return False

_OUT_OF_SCOPE_MSG = (
    "Lo siento, ese tema está fuera de mi alcance.\n"
    "Puedo ayudarte con tus resultados, con diabetes/obesidad y con recomendaciones prácticas "
    "(alimentación y actividad). ¿Qué te gustaría aclarar?"
)

# ----------------------- Helpers -----------------------
def _fmt_num_pct(x: Optional[float], places=1, mult=100.0, default="s/d") -> str:
    try:
        if x is None:
            return default
        return f"{x*mult:.{places}f}%"
    except Exception:
        return default

def _fmt_plain(text: str) -> str:
    return (text or "").replace("\r\n", "\n").strip()

def _safe_get(ctx: Dict[str, Any], *keys, default=None):
    d = ctx
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return d if d is not None else default

def _class_from_value(p: Optional[float], bands: list[float]|tuple[float,float]) -> Optional[str]:
    if p is None: return None
    p33, p66 = bands
    return "BAJO" if p < p33 else ("MEDIO" if p < p66 else "ALTO")

def _imc_label(imc: Optional[float]) -> Optional[str]:
    if imc is None: return None
    try:
        if imc < 18.5: return "bajo peso"
        if imc < 25:   return "peso saludable"
        if imc < 30:   return "sobrepeso"
        if imc < 35:   return "obesidad I"
        if imc < 40:   return "obesidad II"
        return "obesidad III"
    except Exception:
        return None

def _is_general_status_query(t: str) -> bool:
    t = _normalize_text(t)
    return any(kw in t for kw in ["como ves", "cómo ves", "situacion", "situación", "estoy sano", "estoy bien", "como voy", "cómo voy", "que tal voy", "qué tal voy"])

def _build_status_answer(ctx: Dict[str, Any]) -> str:
    """Respuesta determinista y coherente con BAJO/MEDIO/ALTO e IMC."""
    res = ctx.get("results") or {}
    bands = _safe_get(ctx, "bands_effective") or {"diabetes":[0.33,0.66], "obesidad":[0.33,0.66]}
    p_d = res.get("p_diabetes"); p_o = res.get("p_obesidad")
    cls_d = res.get("clase_diabetes") or _class_from_value(p_d, bands["diabetes"])
    cls_o = res.get("clase_obesidad") or _class_from_value(p_o, bands["obesidad"])

    inp = ctx.get("inputs") or {}
    imc = inp.get("imc"); glu = inp.get("glucosa"); a1c = inp.get("hba1c")
    ayunas = inp.get("ayunas")

    imc_txt = _imc_label(imc)
    lns = []
    lns.append(f"Resumen personal:")
    lns.append(f"- Riesgo de diabetes: {_fmt_num_pct(p_d)} ({cls_d}).")
    lns.append(f"- Riesgo de obesidad: {_fmt_num_pct(p_o)} ({cls_o}).")

    if imc is not None:
        lns.append(f"- IMC {imc:.1f} → {imc_txt}.")  

    if glu is not None:
        tag = "en ayunas" if ayunas else "no ayunas"
        lns.append(f"- Glucosa {glu:.0f} mg/dL ({tag}).")

    if a1c is not None:
        lns.append(f"- HbA1c {a1c:.1f}%.")

    lns.append("Nota: las clases BAJO/MEDIO/ALTO se refieren a probabilidad relativa, "
               "no a diagnóstico. El IMC describe tu estado actual de peso.")
    return "\n".join(lns)

# ----------------------- Orquestador -----------------------
class OrquestadorChat:
    def __init__(
        self,
        dal=DAL,
        model_path: Optional[str] = None,
        n_ctx: int = 4096,
        temperature: float = 0.5,
        top_p: float = 0.9,
        max_tokens: int = 512,
    ):
        self.dal = dal
        self.history: Dict[int, List[Dict[str, str]]] = {}
        self.temperature = float(os.getenv("VITALIA_LLM_TEMP", str(temperature)))
        self.top_p = float(os.getenv("VITALIA_LLM_TOP_P", str(top_p)))
        self.max_tokens = int(os.getenv("VITALIA_LLM_MAX_TOK", str(max_tokens)))
        self.n_ctx = int(os.getenv("VITALIA_LLM_CTX", str(n_ctx)))
        self.n_gpu_layers = int(os.getenv("VITALIA_LLM_N_GPU_LAYERS", "0"))
        self.n_threads = int(os.getenv("VITALIA_LLM_THREADS", "0")) or None
        self.n_batch = int(os.getenv("VITALIA_LLM_N_BATCH", "512"))

        self.model_path = model_path or _find_default_model_path()
        self._ready = False
        self._err_init = None
        self.llm = None

        if not _LLAMA_CPP_OK:
            self._err_init = f"ImportError llama_cpp: {_LLAMA_CPP_ERR}"
            try:
                self.dal.log_event("ERROR", "Fallo import llama_cpp (pre)", {
                    "error": self._err_init, "model_path": str(self.model_path)
                })
            except Exception:
                pass
            if CHAT_DEBUG:
                print("[CHAT DEBUG] llama_cpp import fail →", self._err_init)
        else:
            self._init_llm_with_fallbacks()

    def _init_llm_with_fallbacks(self) -> None:
        tried_safe = SAFE_INIT_DEFAULT
        try:
            self._init_llm(safe=SAFE_INIT_DEFAULT)
            self._ready = True
            try:
                self.dal.log_event("INFO", "LLM cargado OK", {
                    "model_path": str(self.model_path),
                    "n_ctx": self.n_ctx,
                    "n_gpu_layers": self.n_gpu_layers,
                    "threads": self.n_threads,
                    "n_batch": self.n_batch,
                    "safe_init": SAFE_INIT_DEFAULT
                })
            except Exception:
                pass
            return
        except Exception as e1:
            self._err_init = f"{type(e1).__name__}: {e1}"

        if not tried_safe:
            try:
                self._init_llm(safe=True)
                self._ready = True
                try:
                    self.dal.log_event("INFO", "LLM cargado OK (retry safe)", {
                        "model_path": str(self.model_path),
                        "safe_params": True
                    })
                except Exception:
                    pass
                return
            except Exception as e2:
                self._err_init = f"{type(e2).__name__}: {e2}"

        try:
            self.dal.log_event("ERROR", "Fallo al inicializar LLM", {
                "model_path": str(self.model_path),
                "error": self._err_init,
                "trace": traceback.format_exc()
            })
        except Exception:
            pass

    def _init_llm(self, safe: bool = False) -> None:
        if not self.model_path:
            raise FileNotFoundError(
                "No se encontró un archivo .gguf. "
                "Define VITALIA_LLM_GGUF o coloca el modelo en 'modelos/'."
            )
        from llama_cpp import Llama
        params: Dict[str, Any] = dict(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layers,
            n_batch=self.n_batch,
            chat_format="llama-3",
            verbose=False,
        )
        if safe:
            params.update({
                "use_mmap": False,
                "use_mlock": False,
                "numa": False,
                "n_batch": min(self.n_batch, 128),
            })
            try:
                if int(params["n_ctx"]) > 4096:
                    params["n_ctx"] = 4096
                if int(params["n_ctx"]) > 2048:
                    params["n_ctx"] = 2048
            except Exception:
                params["n_ctx"] = 2048
            params["n_threads"] = max(1, min(int(self.n_threads or 1), os.cpu_count() or 1))

        self.llm = Llama(**params)
        _ = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": "You are a health assistant."},
                      {"role": "user", "content": "Say 'ok'."}],
            temperature=0.0,
            max_tokens=4
        )

    # -------- estado --------
    def status(self) -> dict:
        return {
            "ready": self._ready,
            "model_path": self.model_path,
            "err_init": self._err_init,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "n_gpu_layers": self.n_gpu_layers,
            "n_batch": self.n_batch,
        }

    def iniciar_para_sesion(self, sesion_id: int, ctx: Dict[str, Any], limpiar_historial: bool = True) -> str:
        if limpiar_historial or sesion_id not in self.history:
            self.history[sesion_id] = []
        return (
            "¡Listo! Ya calculé tus resultados.\n"
            "¿Qué te gustaría saber ahora: explicación breve, ideas de comidas o plan de actividad?"
        )

    # ---------- Prompt ----------
    def _system_prompt(self) -> str:
        return (
            "Eres VitalIA, un asistente de salud claro y empático. "
            "Responde en español latino, en TEXTO PLANO. "
            "Tu alcance: (a) resultados en pantalla y su interpretación, "
            "(b) diabetes tipo 2/prediabetes y obesidad/sobrepeso, "
            "(c) hábitos seguros (alimentación, actividad física), "
            "(d) cómo se calculan las probabilidades con datos MSPAS. "
            "Reglas: 1) No contradigas los hechos del contexto (p_diabetes, p_obesidad, clases BAJO/MEDIO/ALTO). "
            "2) Diferencia 'riesgo' (probabilidad) de 'estado actual' (IMC). "
            "3) Si IMC≥30 no digas 'estás sano'; usa lenguaje respetuoso y práctico. "
            "4) No inventes cifras externas ni fuentes. "
            "Usa 3–7 frases o viñetas con '- ' cuando aplique y termina con una pregunta breve."
        )

    def _contexto_clinico(self, ctx: Dict[str, Any]) -> str:
        inp = ctx.get("inputs", {}) or {}
        pri = ctx.get("priors", {}) or {}
        res = ctx.get("results", {}) or {}
        bands = (ctx.get("bands_effective") or {"diabetes":[0.33,0.66], "obesidad":[0.33,0.66]})
        def _fmt(v, d="-"):
            return d if v is None else v
        return (
            "CTX\n"
            f"Sexo:{_fmt(inp.get('sexo'))} Edad:{_fmt(inp.get('edad'))} "
            f"IMC:{_fmt(round(inp.get('imc'),1) if inp.get('imc') is not None else None)} "
            f"Glu:{_fmt(inp.get('glucosa'))} Ayunas:{_fmt('sí' if inp.get('ayunas') else 'no')} "
            f"A1c:{_fmt(inp.get('hba1c'),'s/d')}\n"
            f"Prev_SOOB:{_fmt(pri.get('prev_soob'),'s/d')} Tasa_DM:{_fmt(pri.get('tasa_diabetes'),'s/d')} "
            f"Dep:{_fmt(pri.get('departamento_label'),'s/d')} Mun:{_fmt(pri.get('municipio_label'),'s/d')}\n"
            f"P(DM):{_fmt(round(res.get('p_diabetes')*100,1) if res.get('p_diabetes') is not None else None)}% "
            f"P(OB):{_fmt(round(res.get('p_obesidad')*100,1) if res.get('p_obesidad') is not None else None)}% "
            f"Cls:{_fmt(res.get('clase_diabetes'))}/{_fmt(res.get('clase_obesidad'))} "
            f"Bands(DM/OB):{bands.get('diabetes')} / {bands.get('obesidad')}"
        )

    def _format_plain(self, text: str) -> str:
        return _fmt_plain(text)

    # ---------- auto-continue ----------
    def _autocontinue_if_cut(self, result: dict, messages: list[dict]) -> Optional[str]:
        try:
            choice = result["choices"][0]
            finish = choice.get("finish_reason") or choice.get("finish_reason_details") or ""
        except Exception:
            finish = ""
        if str(finish).lower() != "length":
            return None
        follow = messages + [
            {"role": "user",
             "content": "Continúa exactamente donde te quedaste y termina en 2–3 frases con un resumen breve y 1 recomendación práctica."}
        ]
        try:
            cont = self.llm.create_chat_completion(
                messages=follow,
                temperature=min(self.temperature, 0.6),
                top_p=self.top_p,
                max_tokens=min(160, self.max_tokens // 3),
            )
            content2 = (cont["choices"][0]["message"]["content"] or "").strip()
            return content2 or None
        except Exception:
            return None

    # ---------- Respuesta no-stream ----------
    def responder(self, sesion_id: int, ctx: Dict[str, Any], mensaje_usuario: str) -> str:
        msg_u = (mensaje_usuario or "").strip()
        if msg_u.lower() == "/status":
            st = self.status()
            return _fmt_plain(
                "Estado del motor de chat (LLM)\n"
                f"- ready: {st['ready']}\n"
                f"- model_path: {st['model_path']}\n"
                f"- n_ctx: {st['n_ctx']} | n_threads: {st['n_threads']} | n_gpu_layers: {st['n_gpu_layers']} | n_batch: {st['n_batch']}\n"
                f"- err_init: {st['err_init'] or '-'}"
            )

        if _is_general_status_query(msg_u) and _has_results(ctx):
            return _build_status_answer(ctx)

        if not _in_scope(msg_u, ctx):
            return _OUT_OF_SCOPE_MSG

        try:
            if not self._ready or self.llm is None:
                try:
                    self.dal.log_event("ERROR", "LLM no listo en responder()", {
                        "model_path": str(self.model_path), "err_init": self._err_init
                    })
                except Exception:
                    pass
                return FALLBACK_MSG if not CHAT_DEBUG else (
                    FALLBACK_MSG + "\n[Chat no disponible: activa VITALIA_LLM_SAFE_INIT=1 si persiste.]"
                )

            sys_prompt = self._system_prompt()
            contexto = self._contexto_clinico(ctx)
            hist = self.history.get(sesion_id, [])[-3:]
            messages = [{"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Contexto para esta sesión:\n{contexto}"}]
            messages.extend(hist)
            messages.append({"role": "user", "content":
                f"{msg_u}\n\n"
                "Condiciones: no contradigas clases BAJO/MEDIO/ALTO ni el IMC. "
                "Si el riesgo es BAJO, evita lenguaje alarmista; si MEDIO/ALTO, sugiere acciones concretas. "
                "Responde en ≤90 palabras, claro y con 3–5 viñetas si aplica."
            })

            result = self.llm.create_chat_completion(
                messages=messages,
                temperature=min(self.temperature, 0.6),
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )

            try:
                choice = result["choices"][0]
                finish_reason = choice.get("finish_reason") or ""
                usage = result.get("usage", {})
                self.dal.log_event("INFO", "LLM usage", {"finish_reason": finish_reason, "usage": usage})
            except Exception:
                pass

            content = (result["choices"][0]["message"]["content"] or "").strip()
            extra = self._autocontinue_if_cut(result, messages)
            if extra:
                content = (content + "\n\n" + extra).strip()

            if not content:
                try:
                    self.dal.log_event("ERROR", "LLM devolvió contenido vacío", {
                        "raw": json.dumps(result, ensure_ascii=False)[:1500]
                    })
                except Exception:
                    pass
                return FALLBACK_MSG

            self.history.setdefault(sesion_id, []).append({"role": "user", "content": msg_u})
            self.history[sesion_id].append({"role": "assistant", "content": content})
            return self._format_plain(content)

        except Exception as e:
            try:
                self.dal.log_event("ERROR", "Excepción en responder()", {
                    "error": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc()
                })
            except Exception:
                pass
            return FALLBACK_MSG

    # ---------- Respuesta streaming ----------
    def responder_streaming(
        self,
        sesion_id: int,
        ctx: Dict[str, Any],
        mensaje_usuario: str,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        msg_u = (mensaje_usuario or "").strip()
        if msg_u.lower() == "/status":
            return self.responder(sesion_id, ctx, msg_u)

        if _is_general_status_query(msg_u) and _has_results(ctx):
            ans = _build_status_answer(ctx)
            if on_delta: on_delta(ans)
            return ans

        if not _in_scope(msg_u, ctx):
            if on_delta: on_delta(_OUT_OF_SCOPE_MSG)
            return _OUT_OF_SCOPE_MSG

        if not self._ready or self.llm is None:
            try:
                self.dal.log_event("ERROR", "LLM no listo en responder_streaming()", {
                    "model_path": str(self.model_path), "err_init": self._err_init
                })
            except Exception:
                pass
            if on_delta:
                on_delta("No puedo responder ahora mismo.")
            return FALLBACK_MSG

        sys_prompt = self._system_prompt()
        contexto = self._contexto_clinico(ctx)
        hist = self.history.get(sesion_id, [])[-3:]
        messages = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Contexto para esta sesión:\n{contexto}"}]
        messages.extend(hist)
        messages.append({"role": "user", "content":
            f"{msg_u}\n\n"
            "Condiciones: no contradigas clases BAJO/MEDIO/ALTO ni el IMC. "
            "Si el riesgo es BAJO, evita lenguaje alarmista; si MEDIO/ALTO, sugiere acciones concretas. "
            "Responde en ≤90 palabras, claro y con 3–5 viñetas si aplica."
        })

        final_text = []
        try:
            stream = self.llm.create_chat_completion(
                messages=messages,
                temperature=min(self.temperature, 0.6),
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                stream=True,
            )

            finish_reason = None
            for chunk in stream:
                try:
                    choice = (chunk.get("choices") or [{}])[0]
                    delta = (choice.get("delta") or {}).get("content") or ""
                    if delta:
                        final_text.append(delta)
                        if on_delta:
                            on_delta(delta)
                    fr = choice.get("finish_reason")
                    if fr:
                        finish_reason = fr
                except Exception:
                    continue

            if str(finish_reason).lower() == "length":
                extra = self._autocontinue_if_cut({"choices": [{"finish_reason": finish_reason}]}, messages)
                if extra:
                    final_text.append("\n\n" + extra)
                    if on_delta:
                        on_delta("\n\n" + extra)

            content = "".join(final_text).strip()
            if not content:
                return FALLBACK_MSG

            self.history.setdefault(sesion_id, []).append({"role": "user", "content": msg_u})
            self.history[sesion_id].append({"role": "assistant", "content": content})
            return self._format_plain(content)

        except Exception as e:
            try:
                self.dal.log_event("ERROR", "Excepción en responder_streaming()", {
                    "error": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc()
                })
            except Exception:
                pass
            if on_delta:
                on_delta("\n\n(Se interrumpió la generación.)")
            return FALLBACK_MSG
