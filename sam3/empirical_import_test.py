"""Empirical import-time dependency test for the SAM3 inference entry path.

Read-only: installs nothing. Iteratively imports the entry module in the
sam3 venv; every ModuleNotFoundError is recorded and stubbed with a
permissive dummy, then retried. The stubbed set == true import-time deps.
Function-level (lazy) imports never fire, so they don't appear here.

Usage: python empirical_import_test.py <sam3_repo_root>
"""
import sys
import types
from pathlib import Path


class _Dummy:
    def __init__(self, name="dummy"):
        self._name = name

    def __getattr__(self, k):
        return _Dummy(f"{self._name}.{k}")

    def __call__(self, *a, **kw):
        return _Dummy(f"{self._name}()")

    def __iter__(self):
        return iter(())

    def __or__(self, o):
        return self

    def __ror__(self, o):
        return self


def make_stub(name: str) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__getattr__ = lambda k: _Dummy(f"{name}.{k}")  # type: ignore[attr-defined]
    m.__path__ = []  # mark as package so submodule imports resolve
    return m


def main(repo_root: str):
    root = Path(repo_root).resolve()
    sys.path.insert(0, str(root))
    # gdino worker also inserts sam3 package dir; keep parity
    sys.path.insert(0, str(root / "sam3"))

    stubbed = []
    for attempt in range(400):
        # clear previously imported sam3 modules so retry re-executes them
        for k in [m for m in sys.modules if m.startswith("sam3")]:
            del sys.modules[k]
        try:
            import sam3.model_builder as mb  # noqa: F401
            from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
            print("IMPORT OK on attempt", attempt + 1)
            break
        except ModuleNotFoundError as e:
            missing = e.name.split(".")[0]
            if missing in {m for m, _ in stubbed}:
                print("LOOP detected on", e.name, "- stub deeper:", e.name)
                # stub the full dotted name instead of top-level
                sys.modules[e.name] = make_stub(e.name)
                stubbed.append((e.name, "nested"))
                continue
            sys.modules[missing] = make_stub(missing)
            stubbed.append((missing, "top"))
        except Exception as e:  # noqa: BLE001
            print("NON-MISSING error (import-time code):", type(e).__name__, e)
            break

    print("\n=== modules that had to be stubbed (import-time deps) ===")
    for name, kind in stubbed:
        print(f"  {name:30s} {kind}")
    print(f"\ntotal: {len(stubbed)}")


if __name__ == "__main__":
    main(sys.argv[1])
