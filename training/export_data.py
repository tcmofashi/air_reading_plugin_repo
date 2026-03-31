import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.air_reading_prompt import (
    build_air_reading_strategy_prompt,
    extract_air_reading_constraint,
    validate_air_reading_constraint,
)


class DataExporter:
    """Export teacher outputs into air-reading training datasets."""

    @staticmethod
    def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not path.exists():
            return records
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                payload = line.strip()
                if not payload:
                    continue
                item = json.loads(payload)
                if isinstance(item, dict):
                    records.append(item)
        return records

    @staticmethod
    def _teacher_output_path(workdir_path: Path) -> Path:
        return workdir_path / "output" / "teacher_output.jsonl"

    @staticmethod
    def _teacher_sample_id(record: dict[str, Any]) -> str:
        sample_id = record.get("sample_id")
        if not sample_id:
            raise ValueError("teacher output record missing sample_id")
        return str(sample_id)

    @classmethod
    def _build_teacher_prompt(
        cls,
        record: dict[str, Any],
        *,
        include_reply: bool,
        include_reasoning: bool,
        include_follow_up_messages: bool,
        prompt_style: str = "default",
    ) -> tuple[str, list[Any]]:
        input_block = record.get("input", {}) if isinstance(record.get("input"), dict) else {}
        supplemental_sections: list[tuple[str, str]] = []

        reply = str(input_block.get("reply") or "").strip()
        if include_reply and reply:
            supplemental_sections.append(("历史 bot 回复", reply))

        reasoning = str(input_block.get("reasoning") or "").strip()
        if include_reasoning and reasoning:
            supplemental_sections.append(("历史 reasoning", reasoning))

        follow_up_messages = input_block.get("follow_up_messages")
        if include_follow_up_messages and isinstance(follow_up_messages, list) and follow_up_messages:
            supplemental_sections.append(
                ("回复后的用户反馈", cls._render_messages(follow_up_messages, fallback="暂无后续聊天记录。"))
            )

        prompt = build_air_reading_strategy_prompt(
            str(input_block.get("prompt") or "无"),
            supplemental_sections=supplemental_sections,
            prompt_style=prompt_style,
        )
        return prompt, follow_up_messages if isinstance(follow_up_messages, list) else []

    @staticmethod
    def _extract_teacher_target_text(record: dict[str, Any]) -> str:
        target = record.get("target")
        constraint = extract_air_reading_constraint(target)
        return validate_air_reading_constraint(constraint)

    @classmethod
    def _build_teacher_train_sample(
        cls,
        record: dict[str, Any],
        *,
        include_reply: bool,
        include_reasoning: bool,
        include_follow_up_messages: bool,
        mode: str,
        prompt_style: str = "default",
    ) -> dict[str, Any]:
        source_block = record.get("source", {}) if isinstance(record.get("source"), dict) else {}
        teacher_block = record.get("teacher", {}) if isinstance(record.get("teacher"), dict) else {}
        meta_block = record.get("meta", {}) if isinstance(record.get("meta"), dict) else {}

        target_text = cls._extract_teacher_target_text(record)
        prompt, follow_up_messages = cls._build_teacher_prompt(
            record,
            include_reply=include_reply,
            include_reasoning=include_reasoning,
            include_follow_up_messages=include_follow_up_messages,
            prompt_style=prompt_style,
        )
        sample_id = cls._teacher_sample_id(record)
        return {
            "sample_id": sample_id,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": target_text},
            ],
            "prompt": prompt,
            "response": target_text,
            "target_text": target_text,
            "source": source_block,
            "teacher": teacher_block,
            "metadata": {
                "chat_id": record.get("chat_id"),
                "timestamp": record.get("timestamp"),
                "has_follow_up_messages": bool(follow_up_messages),
                "teacher_generation_ms": meta_block.get("generation_ms"),
                "source_path": source_block.get("source_path"),
                "mode": mode,
            },
        }

    @classmethod
    def build_teacher_train_sample(cls, record: dict[str, Any], *, prompt_style: str = "default") -> dict[str, Any]:
        return cls._build_teacher_train_sample(
            record,
            include_reply=True,
            include_reasoning=True,
            include_follow_up_messages=True,
            mode="full_context",
            prompt_style=prompt_style,
        )

    @classmethod
    def build_teacher_pre_reply_train_sample(
        cls,
        record: dict[str, Any],
        *,
        prompt_style: str = "default",
    ) -> dict[str, Any]:
        return cls._build_teacher_train_sample(
            record,
            include_reply=False,
            include_reasoning=False,
            include_follow_up_messages=False,
            mode="pre_reply",
            prompt_style=prompt_style,
        )

    @classmethod
    def export_merged_teacher_outputs(
        cls,
        workdir_paths: list[str],
        merged_output_path: str,
        train_output_path: str,
        train_format: str = "full_context",
        manifest_output_path: str | None = None,
    ) -> dict[str, Any]:
        sample_builder = cls.build_teacher_train_sample
        if train_format == "pre_reply":
            sample_builder = cls.build_teacher_pre_reply_train_sample
        elif train_format != "full_context":
            raise ValueError(f"Unsupported train_format: {train_format}")

        merged_path = Path(merged_output_path)
        train_path = Path(train_output_path)
        manifest_path = Path(manifest_output_path) if manifest_output_path else None

        merged_path.parent.mkdir(parents=True, exist_ok=True)
        train_path.parent.mkdir(parents=True, exist_ok=True)
        if manifest_path is not None:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)

        merged_records: list[dict[str, Any]] = []
        train_records: list[dict[str, Any]] = []
        seen_sample_ids: set[str] = set()
        duplicate_sample_ids: list[str] = []
        source_datasets: dict[str, int] = {}
        workdir_summaries: list[dict[str, Any]] = []

        for raw_workdir_path in workdir_paths:
            workdir_path = Path(raw_workdir_path)
            teacher_output_path = cls._teacher_output_path(workdir_path)
            records = cls._load_jsonl_records(teacher_output_path)
            accepted_count = 0
            for record in records:
                sample_id = cls._teacher_sample_id(record)
                if sample_id in seen_sample_ids:
                    duplicate_sample_ids.append(sample_id)
                    continue
                seen_sample_ids.add(sample_id)
                merged_records.append(record)
                train_records.append(sample_builder(record))
                dataset_name = str((record.get("source", {}) or {}).get("dataset") or "unknown")
                source_datasets[dataset_name] = source_datasets.get(dataset_name, 0) + 1
                accepted_count += 1

            workdir_summaries.append(
                {
                    "workdir": str(workdir_path),
                    "teacher_output_path": str(teacher_output_path),
                    "loaded_records": len(records),
                    "accepted_records": accepted_count,
                }
            )

        with open(merged_path, "w", encoding="utf-8") as handle:
            for record in merged_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        with open(train_path, "w", encoding="utf-8") as handle:
            for record in train_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        manifest = {
            "created_at": datetime.now().isoformat(),
            "total_merged": len(merged_records),
            "duplicate_sample_ids": len(duplicate_sample_ids),
            "source_datasets": source_datasets,
            "workdirs": workdir_summaries,
            "merged_output_path": str(merged_path),
            "train_output_path": str(train_path),
            "train_format": train_format,
        }
        if duplicate_sample_ids:
            manifest["duplicate_sample_id_examples"] = duplicate_sample_ids[:20]

        if manifest_path is not None:
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)

        return manifest

    @staticmethod
    def _render_messages(messages: list[Any], fallback: str) -> str:
        if not messages:
            return fallback
        rendered: list[str] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = item.get("role", "user")
            speaker = item.get("speaker_label") or item.get("user_nickname") or role
            content = item.get("content", "")
            if role in {"assistant", "bot"}:
                rendered.append(f"- bot说：{content}")
            else:
                rendered.append(f"- {speaker}说：{content}")
        return "\n".join(rendered) if rendered else fallback
