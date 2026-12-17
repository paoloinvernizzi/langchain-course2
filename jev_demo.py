"""
Demo didattica del pattern "Jev" con LangChain.

Idea chiave: separare
  1) DECIDERE (modello piccolo e veloce, output tipizzato: operazione + indice elemento)
  2) SCRIVERE TESTO (chiamata LLM separata, solo se l'operazione e' TYPE_TEXT)

NOTA: questo NON usa il vero Jev di TypeSafe (serve la sua API key).
Usa un modello piccolo generico per mostrare la stessa architettura.

Setup (PowerShell):
    pip install langchain-anthropic pydantic
    $env:ANTHROPIC_API_KEY = "la-tua-chiave"
    python jev_pattern_demo.py
"""

import json
import os
import time
from typing import Literal, Optional
from dotenv import load_dotenv

load_dotenv()


from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

FAST_MODEL = "gpt-4o-mini"  # modello piccolo = decisioni rapide


def message_text(msg) -> str:
    """Estrae il testo da una risposta LangChain (str o lista di blocchi)."""
    c = msg.content
    if isinstance(c, str):
        return c.strip()
    return "".join(b.get("text", "") for b in c if isinstance(b, dict)).strip()


# =====================================================================
# PARTE 1 - Browser automation: "Jev clicca, il testo lo scrive un altro"
# =====================================================================

class BrowserDecision(BaseModel):
    """Una sola decisione tipizzata: cosa fare e su quale elemento."""
    operation: Literal["CLICK", "TYPE_TEXT", "DONE"]
    target: Optional[int] = Field(None, description="Indice dell'elemento; null se DONE")


decider = ChatOpenAI(
    model=FAST_MODEL,
    temperature=0,
    max_tokens=60,
    api_key=os.environ["OPENAI_API_KEY"],  # oppure una stringa letta da altrove
)
writer = ChatOpenAI(
    model=FAST_MODEL,
    temperature=0,
    max_tokens=60,
    api_key=os.environ["OPENAI_API_KEY"],  # oppure una stringa letta da altrove
)
#decider = ChatAnthropic(model=FAST_MODEL, temperature=0, max_tokens=60)
decide_browser = decider.with_structured_output(BrowserDecision)
#writer = ChatAnthropic(model=FAST_MODEL, temperature=0, max_tokens=60)


class FakeShop:
    """Mini e-commerce simulato: niente browser vero, solo uno stato."""

    def __init__(self):
        self.page = "home"
        self.query = ""
        self.cart = []

    def elements(self) -> dict:
        els = {
            0: "link 'Home'",
            1: "input 'Cerca prodotti'",
            2: "button 'Cerca'",
            3: f"link 'Carrello ({len(self.cart)})'",
        }
        if self.page == "results":
            els[4] = "button 'Aggiungi al carrello' [Scarpe da corsa Pro, 89 EUR]"
            els[5] = "button 'Aggiungi al carrello' [Scarpe da corsa Base, 49 EUR]"
        return els

    def act(self, operation: str, target: int, text: Optional[str] = None):
        if operation == "TYPE_TEXT" and target == 1:
            self.query = text or ""
        elif operation == "CLICK":
            if target == 2 and self.query:
                self.page = "results"
            elif target == 4 and self.page == "results":
                self.cart.append("Scarpe da corsa Pro")
            elif target == 5 and self.page == "results":
                self.cart.append("Scarpe da corsa Base")


def run_browser_agent(goal: str, max_steps: int = 8):
    shop = FakeShop()
    history = []
    t0 = time.perf_counter()

    for step in range(1, max_steps + 1):
        els = shop.elements()
        table = "\n".join(f"[{i}] {desc}" for i, desc in els.items())
        prompt = (
            f"Obiettivo: {goal}\n"
            f"Azioni gia' eseguite: {history or 'nessuna'}\n"
            f"Elementi della pagina:\n{table}\n\n"
            "Scegli UNA sola operazione (CLICK, TYPE_TEXT, DONE) e l'indice dell'elemento. "
            "Usa DONE solo quando l'obiettivo e' raggiunto."
        )

        t = time.perf_counter()
        d = decide_browser.invoke(prompt)
        decide_ms = (time.perf_counter() - t) * 1000

        if d.operation == "DONE":
            print(f"step {step}: DONE ({decide_ms:.0f} ms)")
            break
        if d.target not in els:
            print(f"step {step}: indice non valido {d.target}, mi fermo")
            break

        text = None
        if d.operation == "TYPE_TEXT":
            # Solo qui serve un LLM che "scrive": la decisione e' gia' presa.
            out = writer.invoke(
                f"Scrivi SOLO il testo da digitare nel campo {els[d.target]} "
                f"per raggiungere questo obiettivo: {goal}"
            )
            text = message_text(out)

        print(f"step {step}: {d.operation} [{d.target}] {els[d.target]}"
              f"{' -> ' + repr(text) if text else ''}  ({decide_ms:.0f} ms)")
        shop.act(d.operation, d.target, text)
        history.append(f"{d.operation} {d.target}")

    total = time.perf_counter() - t0
    print(f"Carrello finale: {shop.cart} | tempo totale: {total:.1f} s\n")


# =====================================================================
# PARTE 2 - E-commerce: decisione "a bassa latenza" su un evento di sessione
# =====================================================================

class CartDecision(BaseModel):
    action: Literal["SHOW_DISCOUNT", "SHOW_UPSELL", "DO_NOTHING", "FLAG_FOR_REVIEW"]


RULES = (
    "Sei un motore di decisione per un e-commerce. Dato un evento di sessione in JSON, "
    "scegli UN'azione:\n"
    "- FLAG_FOR_REVIEW se ci sono segnali di frode (molti tentativi di pagamento falliti, "
    "paese spedizione diverso dalla carta).\n"
    "- SHOW_DISCOUNT se il carrello e' abbandonabile (carrello alto, utente in uscita).\n"
    "- SHOW_UPSELL se l'utente sta per pagare con carrello medio.\n"
    "- DO_NOTHING negli altri casi."
)

# max_tokens basso + enum chiuso = poche decine di token in uscita = latenza minima
cart_model = ChatOpenAI(model=FAST_MODEL, temperature=0, max_tokens=30)
decide_cart = cart_model.with_structured_output(CartDecision)


def decide_session(event: dict) -> tuple[str, float]:
    t = time.perf_counter()
    r = decide_cart.invoke([("system", RULES), ("human", json.dumps(event))])
    return r.action, (time.perf_counter() - t) * 1000


def run_ecommerce_demo():
    events = [
        {"cart_value": 240, "exit_intent": True, "failed_payments": 0, "ship_country": "IT", "card_country": "IT"},
        {"cart_value": 60, "exit_intent": False, "failed_payments": 4, "ship_country": "RO", "card_country": "IT"},
        {"cart_value": 70, "exit_intent": False, "failed_payments": 0, "ship_country": "IT", "card_country": "IT", "at_checkout": True},
    ]
    decide_session(events[0])  # warm-up: la prima chiamata include il setup della connessione
    for e in events:
        action, ms = decide_session(e)
        print(f"{action:<17} {ms:6.0f} ms   <- {e}")


if __name__ == "__main__":
    print("=== PARTE 1: browser agent (decisione + testo separati) ===")
    run_browser_agent("Cerca scarpe da corsa e aggiungi al carrello il prodotto piu' economico")

    print("=== PARTE 2: decisioni e-commerce a bassa latenza ===")
    run_ecommerce_demo()
