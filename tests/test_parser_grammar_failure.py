"""A broken tree-sitter grammar must fail loudly, not parse zero nodes.

``CodeParser._get_parser`` used to catch every exception from
``tree_sitter_language_pack.get_parser`` and return ``None``, which
``parse_bytes`` turned into an empty ``([], [])``. A host that cannot
resolve its grammar cache therefore produced a *successful-looking* build
containing no nodes at all -- the exact failure that took a full CI run
plus a hand-built experiment to diagnose.

These tests pin both halves of the split this file's fix introduces:
infrastructure breakage raises, unsupported languages stay quiet. They also
pin the one caller that used to swallow the new error back down to silence.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from crg.parser import (
    CodeParser,
    GrammarUnavailableError,
)

#: The verbatim error tree_sitter_language_pack raises on a host whose
#: grammar cache directory cannot be resolved -- e.g. under a redirected
#: HOME on a network-restricted Linux runner.
_CACHE_ERROR = "Download error: Could not determine system cache directory"


@pytest.fixture
def broken_grammar(monkeypatch):
    """Make every ``tslp.get_parser`` call fail the way a cache-less host does."""

    def _boom(name):
        raise RuntimeError(_CACHE_ERROR)

    monkeypatch.setattr(
        "crg.parser.tslp.get_parser",
        _boom,
    )


class TestGrammarFailureIsLoud:
    """Infrastructure breakage must reach the caller."""

    def test_parse_bytes_raises_instead_of_returning_empty(self, broken_grammar):
        """The regression itself: silent ``([], [])`` becomes a raised error."""
        parser = CodeParser()
        with pytest.raises(GrammarUnavailableError):
            parser.parse_bytes(Path("sample.py"), b"def outer():\n    return 1\n")

    def test_error_names_the_language_the_original_cause_and_a_remedy(
        self, broken_grammar
    ):
        """A bare raise is not enough -- the message has to be actionable."""
        parser = CodeParser()
        with pytest.raises(GrammarUnavailableError) as excinfo:
            parser.parse_bytes(Path("sample.py"), b"x = 1\n")

        message = str(excinfo.value)
        assert "python" in message, "the failing language must be named"
        assert _CACHE_ERROR in message, "the underlying cause must be quoted"
        assert "cache" in message.lower(), "the message must point at a remedy"
        # The original exception stays attached for tracebacks / logging.
        assert isinstance(excinfo.value.__cause__, RuntimeError)

    def test_parse_file_propagates_too(self, broken_grammar, tmp_path):
        """``parse_file`` only absorbs read errors, never grammar errors."""
        source_file = tmp_path / "sample.py"
        source_file.write_text("def outer():\n    return 1\n")

        parser = CodeParser()
        with pytest.raises(GrammarUnavailableError):
            parser.parse_file(source_file)

    def test_every_supported_language_is_covered(self, broken_grammar):
        """The guard applies to the whole supported set, not just Python."""
        parser = CodeParser()
        for suffix in (".py", ".ts", ".go", ".rs", ".java", ".sol"):
            with pytest.raises(GrammarUnavailableError):
                parser.parse_bytes(Path(f"sample{suffix}"), b"x")

    def test_full_build_raises_instead_of_returning_an_empty_graph(
        self, broken_grammar, tmp_path
    ):
        """``full_build`` must not record a host fault as a per-file error.

        Recording it in the returned ``errors`` list let the build finish,
        stamp ``last_build_type`` and report a successful 0-node graph.
        """
        from crg.graph import GraphStore
        from crg.incremental import full_build

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "mod.py").write_text("def outer():\n    return 1\n")

        store = GraphStore(str(tmp_path / "graph.db"))
        try:
            with pytest.raises(GrammarUnavailableError, match=_CACHE_ERROR):
                full_build(repo, store)
            assert store.get_metadata("last_build_type") is None
        finally:
            store.close()

    def test_incremental_update_raises_instead_of_returning_an_empty_graph(
        self, broken_grammar, tmp_path
    ):
        from crg.graph import GraphStore
        from crg.incremental import incremental_update

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "mod.py").write_text("def outer():\n    return 1\n")

        store = GraphStore(str(tmp_path / "graph.db"))
        try:
            with pytest.raises(GrammarUnavailableError, match=_CACHE_ERROR):
                incremental_update(repo, store, changed_files=["mod.py"])
        finally:
            store.close()


class TestBuildToolFailsLoudly:
    """``build_or_update_graph`` and the CLI must report a broken grammar."""

    @pytest.fixture
    def repo(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".git").mkdir()
        (repo / "mod.py").write_text("def outer():\n    return 1\n")
        return repo

    @pytest.mark.parametrize("roots_arg", [None, "extra"])
    def test_full_build_returns_error_status(
        self, broken_grammar, repo, tmp_path, roots_arg
    ):
        from crg.tools import build_or_update_graph

        roots = None
        if roots_arg:
            extra = tmp_path / roots_arg
            extra.mkdir()
            (extra / "other.py").write_text("def other():\n    return 2\n")
            roots = [str(extra)]

        result = build_or_update_graph(
            full_rebuild=True, repo_root=str(repo), roots=roots
        )

        assert result["status"] == "error"
        assert _CACHE_ERROR in result["error"]
        assert "total_nodes" not in result

    def test_cli_build_exits_nonzero_with_stderr_message(
        self, broken_grammar, repo, monkeypatch, capsys
    ):
        import sys

        from crg.cli import main

        monkeypatch.setattr(
            sys,
            "argv",
            ["crg", "graph", "build", "--full-rebuild", "--repo-root", str(repo)],
        )

        assert main() == 1
        assert _CACHE_ERROR in capsys.readouterr().err


class TestGrammarCacheFallback:
    """A host with no resolvable home still gets a writable grammar cache."""

    @pytest.fixture
    def no_home_cache(self, monkeypatch):
        """``tslp.cache_dir()`` raises; ``tslp.configure`` is recorded."""
        configured: list[str] = []

        def _unresolvable():
            raise RuntimeError("Could not determine a cache directory")

        monkeypatch.setattr("crg.parser.tslp.cache_dir", _unresolvable)
        monkeypatch.setattr(
            "crg.parser.tslp.configure",
            lambda config: configured.append(config.cache_dir),
        )
        for var in ("CRG_CACHE_DIR", "N24Q02M_HOME"):
            monkeypatch.delenv(var, raising=False)
        return configured

    def test_crg_cache_dir_env_wins(self, no_home_cache, monkeypatch, tmp_path):
        from crg.parser import _ensure_grammar_cache_dir

        target = tmp_path / "explicit" / "grammars"
        monkeypatch.setenv("CRG_CACHE_DIR", str(target))
        monkeypatch.setenv("N24Q02M_HOME", str(tmp_path / "home"))

        _ensure_grammar_cache_dir()

        assert no_home_cache == [str(target)]
        assert target.is_dir()

    def test_n24q02m_home_is_the_second_choice(
        self, no_home_cache, monkeypatch, tmp_path
    ):
        from crg.parser import _ensure_grammar_cache_dir

        monkeypatch.setenv("N24Q02M_HOME", str(tmp_path / "home"))

        _ensure_grammar_cache_dir()

        expected = tmp_path / "home" / "crg-ts-grammars"
        assert no_home_cache == [str(expected)]
        assert expected.is_dir()

    def test_system_temp_dir_is_the_last_resort(
        self, no_home_cache, monkeypatch, tmp_path
    ):
        from crg.parser import _ensure_grammar_cache_dir

        monkeypatch.setattr("crg.parser.tempfile.gettempdir", lambda: str(tmp_path))

        _ensure_grammar_cache_dir()

        expected = tmp_path / "crg-ts-grammars"
        assert no_home_cache == [str(expected)]
        assert expected.is_dir()

    def test_resolvable_default_is_left_alone(self, monkeypatch):
        from crg.parser import _ensure_grammar_cache_dir

        configured: list[object] = []
        monkeypatch.setattr("crg.parser.tslp.cache_dir", lambda: "/somewhere")
        monkeypatch.setattr("crg.parser.tslp.configure", configured.append)

        _ensure_grammar_cache_dir()

        assert configured == []

    def test_unwritable_fallback_surfaces_as_grammar_unavailable(
        self, no_home_cache, monkeypatch, tmp_path
    ):
        blocker = tmp_path / "file"
        blocker.write_text("not a directory")
        monkeypatch.setenv("CRG_CACHE_DIR", str(blocker / "grammars"))

        with pytest.raises(GrammarUnavailableError, match="CRG_CACHE_DIR"):
            CodeParser()._get_parser("python")

    @pytest.mark.timeout(120)
    def test_stripped_home_environment_still_builds_nodes(self, tmp_path):
        """A fresh interpreter with no HOME / LOCALAPPDATA / USERPROFILE builds.

        ``CRG_CACHE_DIR`` points at the already-downloaded grammars so the test
        needs no network; where the platform resolves a cache without any of
        these variables (Windows), the fallback is simply not needed.
        """
        import os
        import sys

        import tree_sitter_language_pack as tslp

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "mod.py").write_text("def outer():\n    return 1\n")

        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            not in {
                "HOME",
                "USERPROFILE",
                "LOCALAPPDATA",
                "APPDATA",
                "XDG_CACHE_HOME",
                "XDG_DATA_HOME",
                "TREE_SITTER_LANGUAGE_PACK_CACHE_DIR",
            }
        }
        env["CRG_CACHE_DIR"] = str(Path(tslp.cache_dir()).parents[2])
        script = (
            "from crg.graph import GraphStore\n"
            "from crg.incremental import full_build\n"
            f"store = GraphStore({str(tmp_path / 'graph.db')!r})\n"
            f"result = full_build(__import__('pathlib').Path({str(repo)!r}), store)\n"
            "store.close()\n"
            "print('NODES', result['total_nodes'])\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

        assert proc.returncode == 0, proc.stderr
        nodes = int(proc.stdout.split("NODES")[1].split()[0])
        assert nodes > 0


class TestUnsupportedLanguageStaysQuiet:
    """Valid 'nothing to do here' cases must not become crashes."""

    def test_unknown_extension_returns_empty_without_touching_the_grammar(
        self, broken_grammar
    ):
        """A ``.txt`` file is not an error -- and never loads a grammar.

        The booby-trapped ``get_parser`` stays armed here on purpose: reaching
        it at all would raise, so passing proves the unsupported-extension path
        short-circuits before any grammar work.
        """
        parser = CodeParser()
        nodes, edges = parser.parse_bytes(Path("notes.txt"), b"just prose\n")
        assert (nodes, edges) == ([], [])

    def test_unsupported_extension_on_disk_returns_empty(
        self, broken_grammar, tmp_path
    ):
        data_file = tmp_path / "data.csv"
        data_file.write_text("a,b,c\n")

        parser = CodeParser()
        assert CodeParser().parse_file(data_file) == ([], [])
        assert parser.detect_language(data_file) is None

    def test_get_parser_returns_none_for_a_language_crg_does_not_map(self):
        """``_get_parser`` keeps its quiet ``None`` for out-of-set languages.

        This is the branch that must NOT raise: it means "crg does not handle
        this language", which is a fact about the extension map, not a broken
        host.
        """
        parser = CodeParser()
        assert parser._get_parser("brainfuck") is None

    def test_out_of_set_language_stays_quiet_even_when_grammars_are_broken(
        self, broken_grammar
    ):
        """Classification is by supported-set membership, not by luck."""
        parser = CodeParser()
        assert parser._get_parser("brainfuck") is None


class TestHealthyHostIsUnaffected:
    """The fix must not disturb a working install."""

    def test_real_python_parse_still_extracts_nodes(self):
        parser = CodeParser()
        nodes, _edges = parser.parse_bytes(
            Path("sample.py"), b"def outer():\n    return 1\n"
        )
        assert [n for n in nodes if n.kind == "Function"]


def _run_git(repo: str, *args: str) -> None:
    subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True)


@pytest.fixture
def shifted_repo(tmp_path):
    """A repo whose only symbol moved down a line between HEAD~1 and HEAD."""
    repo = tmp_path
    _run_git(str(repo), "init", "--initial-branch=main")
    _run_git(str(repo), "config", "user.email", "test@example.com")
    _run_git(str(repo), "config", "user.name", "test")

    src = repo / "module.py"
    src.write_text("def alpha():\n    return 1\n")
    _run_git(str(repo), "add", "module.py")
    _run_git(str(repo), "commit", "-m", "feat: initial")

    src.write_text("\ndef alpha():\n    return 1\n")
    _run_git(str(repo), "add", "module.py")
    _run_git(str(repo), "commit", "-m", "fix: shift alpha down")
    return repo


class TestReviewDeltaDoesNotSwallowGrammarFailure:
    """``renamed_in_diff`` must not answer "nothing moved" on a broken host.

    ``_get_symbol_lines`` is the one caller of ``parse_bytes`` that catches
    broadly and drops to ``logger.debug`` + ``{}``. Left alone it would
    swallow the very error this change introduces, so the review-delta path
    would keep reporting a clean, empty, wrong answer.
    """

    def test_get_symbol_lines_reraises_grammar_failure(self, broken_grammar):
        """The helper must not convert a host fault into "no symbols"."""
        from crg.tools import _get_symbol_lines

        with pytest.raises(GrammarUnavailableError):
            _get_symbol_lines(CodeParser(), Path("module.py"), b"def alpha():\n")

    def test_get_symbol_lines_still_swallows_ordinary_parse_errors(self):
        """Narrow the catch, do not remove it.

        ``test_renamed_in_diff_exception`` pins that an ordinary per-file
        parse error is skipped rather than failing the whole tool. That
        best-effort contract stays exactly as it was.
        """
        from crg.tools import _get_symbol_lines

        parser = CodeParser()
        with patch.object(
            parser, "parse_bytes", side_effect=Exception("ordinary parse error")
        ):
            assert _get_symbol_lines(parser, Path("module.py"), b"x") == {}

    def test_renamed_in_diff_reports_the_cause_instead_of_no_shifts(
        self, broken_grammar, shifted_repo
    ):
        """The tool result must name the fault, not claim an empty diff."""
        from crg.tools import renamed_in_diff

        result = renamed_in_diff(base="HEAD~1", repo_root=str(shifted_repo))

        assert result["status"] == "error", (
            "a host that cannot parse anything must not report status=ok"
        )
        assert _CACHE_ERROR in result["error"], "the original cause must survive"
        assert "python" in result["error"], "the failing language must be named"
        assert result["shifts"] == []

    def test_renamed_in_diff_still_works_on_a_healthy_host(self, shifted_repo):
        """Regression guard: the real path is untouched."""
        from crg.tools import renamed_in_diff

        result = renamed_in_diff(base="HEAD~1", repo_root=str(shifted_repo))
        assert result["status"] == "ok"
        assert any(s["symbol"] == "alpha" for s in result["shifts"]), result["shifts"]
