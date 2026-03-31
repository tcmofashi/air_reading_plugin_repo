"""Air-reading 离线批处理指针状态管理器。"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class OfflinePointer:
    """离线批处理指针状态管理器"""

    DEFAULT_SCHEMA_VERSION = "1.0"

    def __init__(self, state_path: str = "data/air_reading_offline_state.json"):
        """
        初始化指针状态管理器

        Args:
            state_path: JSON 状态文件路径
        """
        self.state_path = Path(state_path)
        self._state: Dict[str, Any] = {}
        self._ensure_state_file()

    def _ensure_state_file(self):
        """确保状态文件存在，如不存在则初始化"""
        if not self.state_path.exists():
            self._state = self._create_initial_state()
            self._save_state()
        else:
            self._load_state()

    def _create_initial_state(self) -> Dict[str, Any]:
        """创建初始状态"""
        return {
            "schema_version": self.DEFAULT_SCHEMA_VERSION,
            "pointer": {"timestamp": None, "id": None},
            "status": "initialized",
            "last_successful_batch": None,
        }

    def _load_state(self):
        """加载状态文件"""
        with open(self.state_path, "r", encoding="utf-8") as f:
            raw_state = json.load(f)

        # 确保 schema_version 存在
        if "schema_version" not in raw_state:
            raw_state["schema_version"] = self.DEFAULT_SCHEMA_VERSION

        # 确保所有必需字段存在
        if "pointer" not in raw_state:
            raw_state["pointer"] = {"timestamp": None, "id": None}
        if "status" not in raw_state:
            raw_state["status"] = "initialized"
        if "last_successful_batch" not in raw_state:
            raw_state["last_successful_batch"] = None

        self._state = raw_state

    def _save_state(self):
        """原子保存状态文件"""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # 先写入临时文件，再原子替换
        temp_path = self.state_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(self._state, f, indent=2, ensure_ascii=False)
        temp_path.replace(self.state_path)

    def get_state(self) -> Dict[str, Any]:
        """获取完整状态"""
        return self._state.copy()

    def get_pointer(self) -> Dict[str, Optional[float | int]]:
        """获取当前指针"""
        return self._state["pointer"].copy()

    def set_pointer(self, timestamp: Optional[float], id: Optional[int]):
        """设置指针位置"""
        self._state["pointer"] = {"timestamp": timestamp, "id": id}
        self._save_state()

    def advance(self, timestamp: float, id: int):
        """
        推进指针

        规则：
        - 不允许回退到更早的时间戳
        - 相同时间戳时，允许 id 递增
        - 幂等：相同值不改变状态
        """
        current = self._state["pointer"]

        # 检查是否允许推进
        if current["timestamp"] is not None:
            if timestamp < current["timestamp"]:
                # 拒绝回退到更早的时间戳
                return
            if timestamp == current["timestamp"] and id <= current["id"]:
                # 相同时间戳时，id 必须递增
                return

        self._state["pointer"] = {"timestamp": timestamp, "id": id}
        self._save_state()

    def mark_batch_success(self, timestamp: float, id: int):
        """标记批处理成功"""
        self._state["last_successful_batch"] = {
            "timestamp": timestamp,
            "id": id,
            "processed_at": datetime.now().isoformat(),
        }
        self._state["status"] = "completed"
        self._save_state()

    def mark_batch_in_progress(self, timestamp: float, id: int, batch_info: Optional[Dict[str, Any]] = None):
        """标记批处理进行中"""
        self._state["status"] = "in_progress"
        self._state["pointer"] = {"timestamp": timestamp, "id": id}
        if batch_info:
            self._state["current_batch"] = batch_info
        self._save_state()

    def get_recovery_position(self) -> Optional[Dict[str, Any]]:
        """
        获取恢复位置

        优先返回 last_successful_batch，其次返回当前 pointer
        """
        if self._state.get("last_successful_batch"):
            return self._state["last_successful_batch"]
        if self._state["pointer"]["timestamp"] is not None:
            return self._state["pointer"]
        return None
