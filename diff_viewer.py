"""Side-by-Side & Unified Diff Reviewer for AI-Suggested Edits in JUGNU.

Uses Python's difflib to compute unified diffs, structured line-by-line
side-by-side hunks, selective hunk acceptance/rejection, and patched output.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import List, Optional


@dataclass(frozen=True)
class SideBySideLine:
    """One aligned line inside a side-by-side diff hunk."""
    kind: str  # "equal" | "delete" | "insert" | "replace"
    left_no: Optional[int]
    left_text: str
    right_no: Optional[int]
    right_text: str


@dataclass
class DiffHunk:
    """Selectable diff hunk supporting accept/reject patch reconstruction."""
    index: int
    header: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: List[str]
    new_lines: List[str]
    lines: List[SideBySideLine] = field(default_factory=list)
    accepted: bool = True

    @property
    def status_label(self) -> str:
        return "ACCEPTED" if self.accepted else "REJECTED"


def compute_unified_diff(
    original_text: str,
    suggested_text: str,
    fromfile: str = "original",
    tofile: str = "suggested",
    context: int = 3,
) -> str:
    """Compute a standard unified diff string between original and suggested text."""
    old_lines = (original_text or "").splitlines()
    new_lines = (suggested_text or "").splitlines()
    diff_iter = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=fromfile,
        tofile=tofile,
        n=context,
        lineterm="",
    )
    return "\n".join(diff_iter)


def _format_hunk_header(i1: int, i2: int, j1: int, j2: int) -> str:
    old_len = i2 - i1
    new_len = j2 - j1
    old_pos = i1 + 1 if old_len else i1
    new_pos = j1 + 1 if new_len else j1
    return f"@@ -{old_pos},{old_len} +{new_pos},{new_len} @@"


@dataclass
class DiffReviewSession:
    """Interactive diff review state with selective hunk accept/reject and patch export."""
    original_text: str
    suggested_text: str
    hunks: List[DiffHunk] = field(default_factory=list)
    unified_diff_text: str = ""

    def accept_hunk(self, index: int, accepted: bool = True) -> DiffHunk:
        for hunk in self.hunks:
            if hunk.index == index:
                hunk.accepted = bool(accepted)
                return hunk
        raise IndexError(f"Hunk #{index} not found.")

    def reject_hunk(self, index: int) -> DiffHunk:
        return self.accept_hunk(index, False)

    def accept_all(self) -> None:
        for hunk in self.hunks:
            hunk.accepted = True

    def reject_all(self) -> None:
        for hunk in self.hunks:
            hunk.accepted = False

    def build_patched_text(self) -> str:
        """Reconstruct final text by applying only accepted hunks onto original_text."""
        if not self.hunks:
            return self.original_text or ""

        old_lines = (self.original_text or "").splitlines()
        out_lines: List[str] = []
        cursor = 0
        for hunk in self.hunks:
            start = hunk.old_start
            end = start + hunk.old_count
            if start > cursor:
                out_lines.extend(old_lines[cursor:start])
            out_lines.extend(hunk.new_lines if hunk.accepted else hunk.old_lines)
            cursor = end
        if cursor < len(old_lines):
            out_lines.extend(old_lines[cursor:])

        joined = "\n".join(out_lines)
        last_hunk = self.hunks[-1]
        trailing_nl = (
            (self.suggested_text or "").endswith("\n")
            if last_hunk.accepted and (last_hunk.old_start + last_hunk.old_count) >= len(old_lines)
            else (self.original_text or "").endswith("\n")
        )
        if joined and trailing_nl:
            joined += "\n"
        return joined

    def format_side_by_side(self, width: int = 44) -> str:
        """Render a clean plain-text side-by-side comparison table across all hunks."""
        if not self.hunks:
            return ""
        blocks: List[str] = []
        for hunk in self.hunks:
            rows = [f"[Hunk #{hunk.index} - {hunk.status_label}] {hunk.header}"]
            for row in hunk.lines:
                lno = f"{row.left_no:>4}" if row.left_no is not None else "    "
                rno = f"{row.right_no:>4}" if row.right_no is not None else "    "
                ltxt = row.left_text[:width].ljust(width)
                marker = {"equal": " ", "delete": "-", "insert": "+", "replace": "|"}.get(row.kind, " ")
                rows.append(f"{lno} {ltxt} {marker} {rno} {row.right_text}")
            blocks.append("\n".join(rows))
        return "\n\n".join(blocks)


def build_diff_session(original_text: str, suggested_text: str, context: int = 3) -> DiffReviewSession:
    """Analyze original vs suggested text into a DiffReviewSession with side-by-side hunks."""
    orig = original_text or ""
    sugg = suggested_text or ""
    old_lines = orig.splitlines()
    new_lines = sugg.splitlines()

    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    hunks: List[DiffHunk] = []

    for h_idx, group in enumerate(matcher.get_grouped_opcodes(n=context), start=1):
        i1 = group[0][1]
        i2 = group[-1][2]
        j1 = group[0][3]
        j2 = group[-1][4]

        aligned: List[SideBySideLine] = []
        for tag, a1, a2, b1, b2 in group:
            if tag == "equal":
                for offset in range(a2 - a1):
                    aligned.append(SideBySideLine(
                        kind="equal",
                        left_no=a1 + offset + 1,
                        left_text=old_lines[a1 + offset],
                        right_no=b1 + offset + 1,
                        right_text=new_lines[b1 + offset],
                    ))
            elif tag == "delete":
                for i in range(a1, a2):
                    aligned.append(SideBySideLine("delete", i + 1, old_lines[i], None, ""))
            elif tag == "insert":
                for j in range(b1, b2):
                    aligned.append(SideBySideLine("insert", None, "", j + 1, new_lines[j]))
            elif tag == "replace":
                left_slice = list(enumerate(old_lines[a1:a2], start=a1 + 1))
                right_slice = list(enumerate(new_lines[b1:b2], start=b1 + 1))
                for l_pair, r_pair in zip_longest(left_slice, right_slice):
                    aligned.append(SideBySideLine(
                        kind="replace",
                        left_no=l_pair[0] if l_pair else None,
                        left_text=l_pair[1] if l_pair else "",
                        right_no=r_pair[0] if r_pair else None,
                        right_text=r_pair[1] if r_pair else "",
                    ))

        hunks.append(DiffHunk(
            index=h_idx,
            header=_format_hunk_header(i1, i2, j1, j2),
            old_start=i1,
            old_count=i2 - i1,
            new_start=j1,
            new_count=j2 - j1,
            old_lines=old_lines[i1:i2],
            new_lines=new_lines[j1:j2],
            lines=aligned,
            accepted=True,
        ))

    unified = compute_unified_diff(orig, sugg, context=context)
    return DiffReviewSession(
        original_text=orig,
        suggested_text=sugg,
        hunks=hunks,
        unified_diff_text=unified,
    )
