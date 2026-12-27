"""PySide6 UI for JUGNU's Personal Digital Time Capsule.

Includes:
- TimeCapsuleDialog: Dashboard with Upcoming (Locked), Unlocked, and Archived tabs,
  plus an in-app unlock notification banner and empty states.
- CreateCapsuleDialog: Create/Edit dialog with validation, unlock date picker,
  and safe conversation/message linking.
- CapsuleDetailDialog: Reflection view for unlocked/archived capsules displaying
  elapsed time, preserved messages, goals, and archive controls.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QDateTime, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from time_capsule import (
    DEFAULT_CATEGORIES,
    STATUS_ARCHIVED,
    STATUS_LOCKED,
    STATUS_UNLOCKED,
    TimeCapsule,
    TimeCapsuleStore,
    format_elapsed_time,
    format_remaining_time,
    parse_utc_datetime,
    resolve_linked_conversations,
    utc_now,
)


def _fmt_local(iso_str: Optional[str]) -> str:
    """Format a UTC ISO-8601 timestamp in the user's local timezone for display."""
    if not iso_str:
        return "—"
    try:
        dt = parse_utc_datetime(iso_str).astimezone()
        return dt.strftime("%Y-%m-%d %H:%M %Z").strip()
    except ValueError:
        return str(iso_str)[:16]


class CreateCapsuleDialog(QDialog):
    """Dialog to create a new Time Capsule or edit an existing one."""

    def __init__(
        self,
        parent: Optional[QWidget],
        store: TimeCapsuleStore,
        chats: Optional[List[Dict[str, Any]]] = None,
        capsule: Optional[TimeCapsule] = None,
    ):
        super().__init__(parent)
        self.store = store
        self.chats = chats or []
        self.capsule = capsule
        self.is_edit = capsule is not None
        self.saved_capsule: Optional[TimeCapsule] = None

        self.setWindowTitle("Edit Time Capsule" if self.is_edit else "Create Time Capsule")
        self.setMinimumSize(560, 640)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(12)

        header = QLabel(
            "Edit Capsule Metadata & Schedule" if self.is_edit else "Create a Personal Digital Time Capsule"
        )
        header.setStyleSheet("font-size: 14pt; font-weight: 700;")
        layout.addWidget(header)

        form = QFormLayout()
        form.setSpacing(8)

        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("e.g., Letter to my future self")
        form.addRow("Title *:", self.title_input)

        self.category_combo = QComboBox()
        self.category_combo.setEditable(True)
        self.category_combo.addItems(DEFAULT_CATEGORIES)
        form.addRow("Category / Tag:", self.category_combo)

        self.desc_input = QLineEdit()
        self.desc_input.setPlaceholderText("Optional short description")
        form.addRow("Description:", self.desc_input)

        self.unlock_picker = QDateTimeEdit()
        self.unlock_picker.setCalendarPopup(True)
        self.unlock_picker.setDisplayFormat("yyyy-MM-dd HH:mm")
        default_dt = QDateTime.currentDateTime().addDays(30)
        self.unlock_picker.setDateTime(default_dt)
        form.addRow("Unlock Date *:", self.unlock_picker)

        layout.addLayout(form)

        # Personal message / reflection
        msg_label = QLabel("Personal Message or Reflection:")
        msg_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(msg_label)

        self.content_input = QPlainTextEdit()
        self.content_input.setPlaceholderText("Write something meaningful to revisit when this capsule unlocks...")
        self.content_input.setMinimumHeight(110)
        layout.addWidget(self.content_input)

        # Goals / achievements / milestones
        goals_label = QLabel("Goals, Achievements, or Milestones:")
        goals_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(goals_label)

        self.goals_input = QPlainTextEdit()
        self.goals_input.setPlaceholderText("Optional: capture current goals, wins, or milestones...")
        self.goals_input.setMinimumHeight(70)
        layout.addWidget(self.goals_input)

        # Conversation linking (non-destructive)
        link_group = QGroupBox("Link Existing Conversation (Optional)")
        link_layout = QVBoxLayout(link_group)
        link_layout.setSpacing(6)

        self.conv_combo = QComboBox()
        self.conv_combo.addItem("— None —", "")
        for chat in self.chats:
            if isinstance(chat, dict) and chat.get("id"):
                title = str(chat.get("title") or "Untitled Conversation")
                count = len(chat.get("messages") or [])
                self.conv_combo.addItem(f"{title} ({count} msgs)", str(chat["id"]))
        self.conv_combo.currentIndexChanged.connect(self._on_conversation_changed)
        link_layout.addWidget(self.conv_combo)

        self.msg_list = QListWidget()
        self.msg_list.setMaximumHeight(110)
        self.msg_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.msg_list.setVisible(False)
        link_layout.addWidget(self.msg_list)

        hint = QLabel("Original conversations are never modified or deleted.")
        hint.setStyleSheet("font-size: 9pt; opacity: 0.75;")
        link_layout.addWidget(hint)
        layout.addWidget(link_group)

        # Pre-populate if editing
        if self.capsule:
            self.title_input.setText(self.capsule.title)
            self.desc_input.setText(self.capsule.description)
            idx = self.category_combo.findText(self.capsule.category)
            if idx >= 0:
                self.category_combo.setCurrentIndex(idx)
            else:
                self.category_combo.setEditText(self.capsule.category)
            self.content_input.setPlainText(self.capsule.content)
            self.goals_input.setPlainText(self.capsule.goals)
            try:
                local_dt = parse_utc_datetime(self.capsule.unlock_at).astimezone()
                qdt = QDateTime(
                    local_dt.year, local_dt.month, local_dt.day,
                    local_dt.hour, local_dt.minute, local_dt.second
                )
                self.unlock_picker.setDateTime(qdt)
            except ValueError:
                pass
            if self.capsule.linked_conversation_ids:
                first_cid = self.capsule.linked_conversation_ids[0]
                c_idx = self.conv_combo.findData(first_cid)
                if c_idx >= 0:
                    self.conv_combo.setCurrentIndex(c_idx)

        # Validation error label
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #EF4444; font-weight: 600;")
        layout.addWidget(self.error_label)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Save Changes" if self.is_edit else "Seal Time Capsule")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(save_btn)

        layout.addLayout(btn_row)

    def _on_conversation_changed(self) -> None:
        cid = self.conv_combo.currentData()
        self.msg_list.clear()
        if not cid:
            self.msg_list.setVisible(False)
            return

        chat = next((c for c in self.chats if isinstance(c, dict) and str(c.get("id")) == str(cid)), None)
        if not chat:
            self.msg_list.setVisible(False)
            return

        messages = chat.get("messages") or []
        if not messages:
            self.msg_list.setVisible(False)
            return

        self.msg_list.setVisible(True)
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").capitalize()
            text = str(msg.get("content") or "").replace("\n", " ")
            snippet = text[:80] + ("…" if len(text) > 80 else "")
            item = QListWidgetItem(f"[{role}] {snippet}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, {
                "conversation_id": str(cid),
                "conversation_title": str(chat.get("title") or "Untitled Conversation"),
                "role": str(msg.get("role") or "user"),
                "content": str(msg.get("content") or ""),
                "timestamp": str(msg.get("timestamp") or chat.get("created_at") or ""),
                "index": idx,
            })
            self.msg_list.addItem(item)

    def _collect_linked_data(self) -> tuple[List[str], List[Dict[str, Any]]]:
        cid = self.conv_combo.currentData()
        if not cid:
            return [], []
        selected_msgs: List[Dict[str, Any]] = []
        for i in range(self.msg_list.count()):
            item = self.msg_list.item(i)
            if item.checkState() == Qt.Checked:
                data = item.data(Qt.UserRole)
                if isinstance(data, dict):
                    selected_msgs.append(data)
        return [str(cid)], selected_msgs

    def _on_save(self) -> None:
        self.error_label.setText("")
        title = self.title_input.text().strip()
        desc = self.desc_input.text().strip()
        category = self.category_combo.currentText().strip() or "Reflection"
        content = self.content_input.toPlainText().strip()
        goals = self.goals_input.toPlainText().strip()

        qdt = self.unlock_picker.dateTime()
        local_dt = qdt.toPython()
        if local_dt.tzinfo is None:
            local_dt = local_dt.astimezone()
        unlock_utc = local_dt.astimezone(timezone.utc)

        conv_ids, selected_msgs = self._collect_linked_data()

        try:
            if self.is_edit and self.capsule is not None:
                self.saved_capsule = self.store.update_capsule(
                    self.capsule.id,
                    title=title,
                    description=desc,
                    content=content,
                    goals=goals,
                    category=category,
                    unlock_at=unlock_utc,
                    linked_conversation_ids=conv_ids,
                    linked_messages=selected_msgs,
                )
            else:
                self.saved_capsule = self.store.create_capsule(
                    title=title,
                    unlock_at=unlock_utc,
                    content=content,
                    description=desc,
                    goals=goals,
                    category=category,
                    linked_conversation_ids=conv_ids,
                    linked_messages=selected_msgs,
                )
        except (ValueError, KeyError, OSError) as exc:
            self.error_label.setText(str(exc))
            return

        self.accept()


class CapsuleDetailDialog(QDialog):
    """Reflection view for revisiting an unlocked or archived Time Capsule."""

    def __init__(
        self,
        parent: Optional[QWidget],
        store: TimeCapsuleStore,
        capsule: TimeCapsule,
        chats: Optional[List[Dict[str, Any]]] = None,
    ):
        super().__init__(parent)
        self.store = store
        self.capsule = capsule
        self.chats = chats or []
        self.changed = False

        self.setWindowTitle(f"Time Capsule — {capsule.title}")
        self.setMinimumSize(580, 560)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        outer.setSpacing(12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setSpacing(12)

        # Header
        title_lbl = QLabel(self.capsule.title)
        title_lbl.setWordWrap(True)
        title_lbl.setStyleSheet("font-size: 16pt; font-weight: 700;")
        layout.addWidget(title_lbl)

        meta_lbl = QLabel(
            f"Category: {self.capsule.category}   •   "
            f"Created: {_fmt_local(self.capsule.created_at)}   •   "
            f"Unlocked: {_fmt_local(self.capsule.unlock_at)}"
        )
        meta_lbl.setWordWrap(True)
        meta_lbl.setStyleSheet("font-size: 9.5pt; opacity: 0.8;")
        layout.addWidget(meta_lbl)

        elapsed_lbl = QLabel(
            f"Time elapsed between creation and unlock: "
            f"{format_elapsed_time(self.capsule.created_at, self.capsule.unlock_at)}"
        )
        elapsed_lbl.setStyleSheet("font-weight: 600;")
        layout.addWidget(elapsed_lbl)

        if self.capsule.description:
            desc_lbl = QLabel(self.capsule.description)
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet("font-style: italic; opacity: 0.85;")
            layout.addWidget(desc_lbl)

        # Personal Reflection
        if self.capsule.content:
            msg_group = QGroupBox("Personal Message / Reflection")
            msg_layout = QVBoxLayout(msg_group)
            msg_view = QPlainTextEdit()
            msg_view.setReadOnly(True)
            msg_view.setPlainText(self.capsule.content)
            msg_view.setMinimumHeight(110)
            msg_layout.addWidget(msg_view)
            layout.addWidget(msg_group)

        # Goals & Achievements
        if self.capsule.goals:
            goals_group = QGroupBox("Goals, Achievements & Milestones")
            goals_layout = QVBoxLayout(goals_group)
            goals_view = QPlainTextEdit()
            goals_view.setReadOnly(True)
            goals_view.setPlainText(self.capsule.goals)
            goals_view.setMinimumHeight(80)
            goals_layout.addWidget(goals_view)
            layout.addWidget(goals_group)

        # Preserved Conversation Content
        if self.capsule.linked_messages or self.capsule.linked_conversation_ids:
            conv_group = QGroupBox("Preserved Conversation Context")
            conv_layout = QVBoxLayout(conv_group)
            available, missing = resolve_linked_conversations(self.capsule, self.chats)

            if missing:
                notice = QLabel(
                    f"Note: {len(missing)} linked original conversation(s) are no longer in history. "
                    "Any preserved message snapshots are shown below."
                )
                notice.setWordWrap(True)
                notice.setStyleSheet("font-size: 9pt; opacity: 0.8;")
                conv_layout.addWidget(notice)

            if self.capsule.linked_messages:
                lines: List[str] = []
                for msg in self.capsule.linked_messages:
                    role = str(msg.get("role") or "user").capitalize()
                    ts = msg.get("timestamp")
                    ts_part = f" ({_fmt_local(ts)})" if ts else ""
                    lines.append(f"[{role}]{ts_part}\n{msg.get('content', '')}\n")
                snap_view = QPlainTextEdit()
                snap_view.setReadOnly(True)
                snap_view.setPlainText("\n".join(lines).strip())
                snap_view.setMinimumHeight(120)
                conv_layout.addWidget(snap_view)
            elif available:
                for chat in available:
                    ctitle = str(chat.get("title") or "Untitled Conversation")
                    conv_layout.addWidget(QLabel(f"Linked: {ctitle} ({len(chat.get('messages') or [])} messages)"))

            layout.addWidget(conv_group)

        layout.addStretch()
        scroll.setWidget(body)
        outer.addWidget(scroll)

        # Buttons
        btn_row = QHBoxLayout()
        is_archived = self.capsule.status == STATUS_ARCHIVED
        self.archive_btn = QPushButton("Unarchive" if is_archived else "Archive Memory")
        self.archive_btn.clicked.connect(self._toggle_archive)
        btn_row.addWidget(self.archive_btn)

        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        outer.addLayout(btn_row)

    def _toggle_archive(self) -> None:
        try:
            if self.capsule.status == STATUS_ARCHIVED:
                self.capsule = self.store.unarchive_capsule(self.capsule.id)
                self.archive_btn.setText("Archive Memory")
            else:
                self.capsule = self.store.archive_capsule(self.capsule.id)
                self.archive_btn.setText("Unarchive")
            self.changed = True
        except (KeyError, PermissionError, OSError) as exc:
            QMessageBox.warning(self, "Time Capsule", str(exc))


class TimeCapsuleDialog(QDialog):
    """Main Time Capsule Dashboard with Upcoming, Unlocked, and Archived views."""

    capsule_opened = Signal(str)

    def __init__(
        self,
        parent: Optional[QWidget],
        store: TimeCapsuleStore,
        chats_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
    ):
        super().__init__(parent)
        self.store = store
        self._chats_provider = chats_provider

        self.setWindowTitle("JUGNU — Time Capsule")
        self.setMinimumSize(700, 560)
        self._build_ui()
        self.refresh()

    def _get_chats(self) -> List[Dict[str, Any]]:
        if self._chats_provider is None:
            return []
        try:
            return list(self._chats_provider() or [])
        except Exception:
            return []

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        # Header row
        header_row = QHBoxLayout()
        title_lbl = QLabel("Personal Digital Time Capsule")
        title_lbl.setStyleSheet("font-size: 15pt; font-weight: 700;")
        header_row.addWidget(title_lbl)
        header_row.addStretch()

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)
        header_row.addWidget(refresh_btn)

        create_btn = QPushButton("+ New Capsule")
        create_btn.setDefault(True)
        create_btn.clicked.connect(self._on_create)
        header_row.addWidget(create_btn)
        layout.addLayout(header_row)

        # Notification banner for newly unlocked capsules
        self.notif_banner = QFrame()
        self.notif_banner.setFrameShape(QFrame.StyledPanel)
        banner_layout = QHBoxLayout(self.notif_banner)
        banner_layout.setContentsMargins(12, 8, 12, 8)
        self.notif_label = QLabel("")
        self.notif_label.setWordWrap(True)
        self.notif_label.setStyleSheet("font-weight: 600;")
        banner_layout.addWidget(self.notif_label, 1)
        self.notif_open_btn = QPushButton("Open Now")
        self.notif_open_btn.clicked.connect(self._on_open_notified)
        banner_layout.addWidget(self.notif_open_btn)
        self.notif_banner.setVisible(False)
        self._pending_open_id: Optional[str] = None
        layout.addWidget(self.notif_banner)

        # Tabs
        self.tabs = QTabWidget()
        self.upcoming_tab = self._create_list_tab("upcoming")
        self.unlocked_tab = self._create_list_tab("unlocked")
        self.archived_tab = self._create_list_tab("archived")

        self.tabs.addTab(self.upcoming_tab["widget"], "Upcoming")
        self.tabs.addTab(self.unlocked_tab["widget"], "Unlocked")
        self.tabs.addTab(self.archived_tab["widget"], "Archived")
        layout.addWidget(self.tabs, 1)

        # Action bar
        action_row = QHBoxLayout()
        self.open_btn = QPushButton("Open Capsule")
        self.open_btn.clicked.connect(self._on_open_selected)
        action_row.addWidget(self.open_btn)

        self.edit_btn = QPushButton("Edit")
        self.edit_btn.clicked.connect(self._on_edit_selected)
        action_row.addWidget(self.edit_btn)

        self.archive_btn = QPushButton("Archive / Unarchive")
        self.archive_btn.clicked.connect(self._on_toggle_archive_selected)
        action_row.addWidget(self.archive_btn)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._on_delete_selected)
        action_row.addWidget(self.delete_btn)

        action_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        action_row.addWidget(close_btn)
        layout.addLayout(action_row)

        self.tabs.currentChanged.connect(self._update_action_buttons)

    def _create_list_tab(self, kind: str) -> Dict[str, Any]:
        widget = QWidget()
        vbox = QVBoxLayout(widget)
        vbox.setContentsMargins(6, 6, 6, 6)

        list_widget = QListWidget()
        list_widget.itemDoubleClicked.connect(lambda _item: self._on_open_selected())
        list_widget.currentRowChanged.connect(lambda _row: self._update_action_buttons())
        vbox.addWidget(list_widget, 1)

        empty_messages = {
            "upcoming": "No upcoming locked capsules. Click '+ New Capsule' to preserve a memory for your future self.",
            "unlocked": "No unlocked capsules yet. Capsules appear here automatically when their unlock date arrives.",
            "archived": "No archived capsules yet. Archive opened capsules to keep your memories organized.",
        }
        empty_label = QLabel(empty_messages[kind])
        empty_label.setAlignment(Qt.AlignCenter)
        empty_label.setWordWrap(True)
        empty_label.setStyleSheet("padding: 28px; opacity: 0.7;")
        vbox.addWidget(empty_label)

        return {"widget": widget, "list": list_widget, "empty": empty_label}

    def _active_list(self) -> QListWidget:
        idx = self.tabs.currentIndex()
        if idx == 0:
            return self.upcoming_tab["list"]
        if idx == 1:
            return self.unlocked_tab["list"]
        return self.archived_tab["list"]

    def _selected_preview(self) -> Optional[Dict[str, Any]]:
        lw = self._active_list()
        item = lw.currentItem()
        if item is None:
            return None
        data = item.data(Qt.UserRole)
        return data if isinstance(data, dict) else None

    def _update_action_buttons(self) -> None:
        preview = self._selected_preview()
        has_sel = preview is not None
        idx = self.tabs.currentIndex()
        self.open_btn.setEnabled(has_sel and idx != 0)
        self.edit_btn.setEnabled(has_sel)
        self.archive_btn.setEnabled(has_sel and idx != 0)
        self.delete_btn.setEnabled(has_sel)

    def refresh(self) -> None:
        now = utc_now()
        pending = self.store.get_pending_notifications(now)
        if pending:
            first = pending[0]
            self._pending_open_id = first.id
            if len(pending) == 1:
                self.notif_label.setText(f"Capsule Unlocked: \"{first.title}\" is ready to open.")
            else:
                self.notif_label.setText(f"{len(pending)} capsules unlocked! Latest: \"{first.title}\"")
            self.notif_banner.setVisible(True)
            self.store.mark_notifications_sent([c.id for c in pending])
        else:
            self.notif_banner.setVisible(False)
            self._pending_open_id = None

        self._populate_tab(self.upcoming_tab, self.store.list_upcoming(now), locked=True)
        self._populate_tab(self.unlocked_tab, self.store.list_unlocked(now), locked=False)
        self._populate_tab(self.archived_tab, self.store.list_archived(now), locked=False)

        self.tabs.setTabText(0, f"Upcoming ({self.upcoming_tab['list'].count()})")
        self.tabs.setTabText(1, f"Unlocked ({self.unlocked_tab['list'].count()})")
        self.tabs.setTabText(2, f"Archived ({self.archived_tab['list'].count()})")
        self._update_action_buttons()

    def _populate_tab(self, tab: Dict[str, Any], items: List[Dict[str, Any]], locked: bool) -> None:
        lw: QListWidget = tab["list"]
        empty: QLabel = tab["empty"]
        lw.clear()
        for info in items:
            if locked:
                text = (
                    f"{info['title']}  [{info['category']}]\n"
                    f"Locked until {_fmt_local(info['unlock_at'])}  •  {info['remaining']}"
                )
            else:
                text = (
                    f"{info['title']}  [{info['category']}]\n"
                    f"Unlocked: {_fmt_local(info['unlock_at'])}"
                )
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, info)
            lw.addItem(item)
        lw.setVisible(bool(items))
        empty.setVisible(not items)

    def _on_create(self) -> None:
        dlg = CreateCapsuleDialog(self, self.store, chats=self._get_chats())
        if dlg.exec() == QDialog.Accepted:
            self.refresh()

    def _on_open_notified(self) -> None:
        if self._pending_open_id:
            self._open_by_id(self._pending_open_id)

    def _open_by_id(self, capsule_id: str) -> None:
        try:
            cap = self.store.open_capsule(capsule_id)
        except PermissionError as exc:
            QMessageBox.information(self, "Capsule Locked", str(exc))
            return
        except KeyError as exc:
            QMessageBox.warning(self, "Time Capsule", str(exc))
            self.refresh()
            return

        self.capsule_opened.emit(cap.id)
        dlg = CapsuleDetailDialog(self, self.store, cap, chats=self._get_chats())
        dlg.exec()
        self.refresh()

    def _on_open_selected(self) -> None:
        preview = self._selected_preview()
        if not preview:
            return
        if preview.get("status") == STATUS_LOCKED:
            QMessageBox.information(
                self,
                "Capsule Locked",
                f"\"{preview.get('title')}\" is sealed until {_fmt_local(preview.get('unlock_at'))}.\n"
                f"{preview.get('remaining', '')}",
            )
            return
        self._open_by_id(str(preview["id"]))

    def _on_edit_selected(self) -> None:
        preview = self._selected_preview()
        if not preview:
            return
        cap = next((c for c in self.store.capsules if c.id == preview["id"]), None)
        if cap is None:
            return
        dlg = CreateCapsuleDialog(self, self.store, chats=self._get_chats(), capsule=cap)
        if dlg.exec() == QDialog.Accepted:
            self.refresh()

    def _on_toggle_archive_selected(self) -> None:
        preview = self._selected_preview()
        if not preview:
            return
        try:
            if preview.get("status") == STATUS_ARCHIVED:
                self.store.unarchive_capsule(str(preview["id"]))
            else:
                self.store.archive_capsule(str(preview["id"]))
            self.refresh()
        except (KeyError, PermissionError, OSError) as exc:
            QMessageBox.warning(self, "Time Capsule", str(exc))

    def _on_delete_selected(self) -> None:
        preview = self._selected_preview()
        if not preview:
            return
        reply = QMessageBox.question(
            self,
            "Delete Time Capsule",
            f"Permanently delete \"{preview.get('title')}\"?\n\n"
            "Any linked original conversations will NOT be deleted.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.store.delete_capsule(str(preview["id"]))
            self.refresh()
