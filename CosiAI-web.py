from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
import re
from typing import Callable


@dataclass
class Message:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


@dataclass
class KnowledgeEntry:
    topic: str
    fact: str
    added_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class CosiMemory:
    def __init__(self, filepath: str = "cosiai_memory.json", max_history: int = 100) -> None:
        self.filepath = filepath
        self.history: deque[Message] = deque(maxlen=max_history)
        self.knowledge: list[KnowledgeEntry] = []
        self.notes: list[str] = []
        self.preferences: dict[str, str] = {"tono": "amichevole", "lingua": "it"}
        self.load()

    def add_message(self, role: str, content: str) -> None:
        self.history.append(Message(role=role, content=content))

    def remember_fact(self, topic: str, fact: str) -> None:
        topic_clean = topic.strip().lower() or "generale"
        fact_clean = fact.strip()
        if fact_clean:
            self.knowledge.append(KnowledgeEntry(topic=topic_clean, fact=fact_clean))

    def add_note(self, note: str) -> None:
        clean = note.strip()
        if clean:
            self.notes.append(f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}] {clean}")

    def search_knowledge(self, query: str) -> list[KnowledgeEntry]:
        tokens = set(re.findall(r"\w+", query.lower()))
        if not tokens:
            return []
        matches: list[tuple[int, KnowledgeEntry]] = []
        for entry in self.knowledge:
            haystack = set(re.findall(r"\w+", f"{entry.topic} {entry.fact}".lower()))
            score = len(tokens & haystack)
            if score > 0:
                matches.append((score, entry))
        matches.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in matches[:5]]

    def to_dict(self) -> dict[str, object]:
        return {
            "history": [msg.__dict__ for msg in self.history],
            "knowledge": [item.__dict__ for item in self.knowledge],
            "notes": self.notes,
            "preferences": self.preferences,
        }

    def save(self) -> None:
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return

        for item in data.get("history", []):
            if isinstance(item, dict) and "role" in item and "content" in item:
                self.history.append(
                    Message(
                        role=str(item["role"]),
                        content=str(item["content"]),
                        timestamp=str(item.get("timestamp", "")),
                    )
                )

        for item in data.get("knowledge", []):
            if isinstance(item, dict) and "fact" in item:
                self.knowledge.append(
                    KnowledgeEntry(
                        topic=str(item.get("topic", "generale")),
                        fact=str(item["fact"]),
                        added_at=str(item.get("added_at", "")),
                    )
                )

        notes = data.get("notes", [])
        if isinstance(notes, list):
            self.notes = [str(n) for n in notes]

        prefs = data.get("preferences", {})
        if isinstance(prefs, dict):
            for k, v in prefs.items():
                self.preferences[str(k)] = str(v)


class CosiToolbox:
    def __init__(self, memory: CosiMemory) -> None:
        self.memory = memory
        self._safe_math_env: dict[str, object] = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sqrt": math.sqrt,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "log": math.log10,
            "ln": math.log,
            "pi": math.pi,
            "e": math.e,
        }
        self.tools: dict[str, Callable[[str], str]] = {
            "time": self.get_time,
            "calc": self.calculate,
            "note": self.save_note,
            "notes": self.list_notes,
            "learn": self.learn_fact,
            "recall": self.recall_facts,
            "stats": self.session_stats,
        }

    def get_time(self, _: str = "") -> str:
        now = datetime.now()
        return f"Sono le {now.strftime('%H:%M:%S')} del {now.strftime('%d/%m/%Y')}."

    def calculate(self, expr: str) -> str:
        cleaned = expr.strip().replace("^", "**")
        if not cleaned:
            return "Dimmi quale espressione matematica vuoi calcolare."
        if not re.fullmatch(r"[0-9a-zA-Z_+\-*/().,\s**]+", cleaned):
            return "Posso calcolare solo espressioni numeriche e funzioni matematiche base."
        try:
            result = eval(cleaned, {"__builtins__": {}}, self._safe_math_env)
            return f"Risultato di `{expr.strip()}`: **{result}**"
        except Exception:
            return "Non sono riuscito a calcolare quell'espressione. Controlla la sintassi."

    def save_note(self, text: str) -> str:
        if not text.strip():
            return "Scrivi il testo della nota da salvare."
        self.memory.add_note(text)
        self.memory.save()
        return f"Nota salvata: \"{text.strip()}\""

    def list_notes(self, _: str = "") -> str:
        if not self.memory.notes:
            return "Non hai ancora note salvate."
        return "Le tue note:\n" + "\n".join(f"- {n}" for n in self.memory.notes[-10:])

    def learn_fact(self, raw: str) -> str:
        if ":" in raw:
            topic, fact = raw.split(":", 1)
        else:
            topic, fact = "generale", raw
        if not fact.strip():
            return "Dimmi cosa vuoi che impari (es. `impara cucina: la carbonara non vuole la panna`)."
        self.memory.remember_fact(topic, fact)
        self.memory.save()
        return f"Perfetto, ho memorizzato su [{topic.strip().lower()}]: {fact.strip()}"

    def recall_facts(self, query: str) -> str:
        if not query.strip():
            if not self.memory.knowledge:
                return "La mia base di conoscenza è ancora vuota."
            recent = self.memory.knowledge[-5:]
            return "Ultime cose che ricordo:\n" + "\n".join(
                f"- [{k.topic}] {k.fact}" for k in recent
            )
        hits = self.memory.search_knowledge(query)
        if not hits:
            return f"Non ho trovato ricordi legati a '{query.strip()}'."
        return "Ecco cosa ricordo:\n" + "\n".join(f"- [{h.topic}] {h.fact}" for h in hits)

    def session_stats(self, _: str = "") -> str:
        user_msgs = sum(1 for m in self.memory.history if m.role == "user")
        ai_msgs = sum(1 for m in self.memory.history if m.role == "assistant")
        words = Counter(
            word.lower()
            for m in self.memory.history
            if m.role == "user"
            for word in re.findall(r"[a-zA-Zàèéìòù]{3,}", m.content)
        )
        top_words = ", ".join(w for w, _ in words.most_common(5)) or "nessuna"
        return (
            f"Statistiche CosiAI: {user_msgs} messaggi utente, {ai_msgs} risposte, "
            f"{len(self.memory.knowledge)} nozioni, {len(self.memory.notes)} note. "
            f"Parole più usate: {top_words}."
        )


class CosiAI:
    def __init__(self, name: str = "CosiAI", memory_file: str = "cosiai_memory.json") -> None:
        self.name = name
        self.memory = CosiMemory(filepath=memory_file)
        self.toolbox = CosiToolbox(self.memory)
        self.intent_keywords: dict[str, set[str]] = {
            "greeting": {"ciao", "buongiorno", "buonasera", "salve", "ehi", "hey"},
            "farewell": {"arrivederci", "addio", "notte", "esci", "chiudi", "bye"},
            "help": {"aiuto", "comandi", "cosa", "sai", "fare", "funzioni"},
            "mood": {"come", "stai", "tutto", "bene", "umore"},
        }

    def _detect_intent(self, text: str) -> str:
        tokens = set(re.findall(r"\w+", text.lower()))
        best_intent = "chat"
        best_score = 0
        for intent, keywords in self.intent_keywords.items():
            score = len(tokens & keywords)
            if score > best_score:
                best_score = score
                best_intent = intent
        return best_intent

    def _route_command(self, text: str) -> str | None:
        stripped = text.strip()
        lower = stripped.lower()

        if lower in {"ora", "che ore sono", "data", "che giorno è"}:
            return self.toolbox.get_time()
        if lower.startswith(("calcola ", "calc ")):
            expr = stripped.split(" ", 1)[1] if " " in stripped else ""
            return self.toolbox.calculate(expr)
        if lower.startswith(("nota ", "ricordami di annotare ")):
            note_text = stripped.split(" ", 1)[1] if " " in stripped else ""
            return self.toolbox.save_note(note_text)
        if lower in {"note", "mostra note", "le mie note"}:
            return self.toolbox.list_notes()
        if lower.startswith(("impara ", "ricorda ")):
            fact_text = stripped.split(" ", 1)[1] if " " in stripped else ""
            return self.toolbox.learn_fact(fact_text)
        if lower.startswith(("cosa sai su ", "cerca ", "ricordi ")):
            query = re.sub(r"^(cosa sai su|cerca|ricordi)\s+", "", lower, flags=re.IGNORECASE)
            return self.toolbox.recall_facts(query)
        if lower in {"statistiche", "stats"}:
            return self.toolbox.session_stats()
        return None

