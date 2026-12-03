"""Check that Neo4j and the LLM (config.LLM_PROVIDER) are reachable. Run: python scripts/check_setup.py"""

import requests
from neo4j import GraphDatabase

from memo import config


def check_neo4j():
    try:
        with GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)) as driver:
            driver.verify_connectivity()
            records, _, _ = driver.execute_query("CALL dbms.components() YIELD name, versions RETURN name, versions[0] AS v")
            r = records[0]
            return True, f"{r['name']} {r['v']} at {config.NEO4J_URI}"
    except Exception as e:  # noqa: BLE001 - we only want a readable message here
        return False, (f"{type(e).__name__}: {e}\n    fix: in Neo4j Desktop, start your local instance, and check that "
                       f"NEO4J_PASSWORD in {config.ENV_FILE} matches its password")


def check_groq():
    if not config.GROQ_API_KEY:
        return False, (f"GROQ_API_KEY is not set\n    fix: open {config.ENV_FILE} and paste your key after "
                       "GROQ_API_KEY=  (get one at https://console.groq.com/keys)")
    try:
        resp = requests.get(f"{config.GROQ_URL}/models", timeout=10,
                            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"})
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}\n    fix: check your internet connection"
    if resp.status_code == 401:
        return False, "Groq rejected the API key (HTTP 401)\n    fix: create a new key at https://console.groq.com/keys"
    if resp.status_code != 200:
        return False, f"Groq returned HTTP {resp.status_code}: {resp.text[:200]}"
    names = [m["id"] for m in resp.json().get("data", [])]
    if config.GROQ_MODEL not in names:
        return False, f"key OK, but {config.GROQ_MODEL} is not available\n    fix: pick one of {sorted(names)}"
    return True, f"{config.GROQ_MODEL} available (API key OK)"


def check_ollama():
    try:
        tags = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).json()
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}\n    fix: run `ollama serve`"
    names = [m["name"] for m in tags.get("models", [])]
    if config.OLLAMA_MODEL not in names:
        return False, f"server up, but {config.OLLAMA_MODEL} missing (have: {names})\n    fix: ollama pull {config.OLLAMA_MODEL}"
    return True, f"{config.OLLAMA_MODEL} available at {config.OLLAMA_URL}"


def main():
    llm_check = {"groq": check_groq, "ollama": check_ollama}[config.LLM_PROVIDER]
    all_ok = True
    for name, check in [("Neo4j", check_neo4j), (f"LLM ({config.LLM_PROVIDER})", llm_check)]:
        ok, msg = check()
        all_ok &= ok
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {msg}")
    print("\nAll good, ready for the next phase." if all_ok else "\nSomething is not ready yet (see fixes above).")


if __name__ == "__main__":
    main()
