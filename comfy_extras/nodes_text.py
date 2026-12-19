import hashlib
import json
import os
from pathlib import Path
from typing_extensions import override
from comfy_api.latest import io, ComfyExtension, ui
import folder_paths


def _input_text_file(input_dir: Path, path: Path) -> Path | None:
    if path.suffix.lower() != ".txt":
        return None
    resolved = Path(os.path.realpath(path))
    if resolved.suffix.lower() != ".txt" or not folder_paths.is_within_directory(input_dir, resolved):
        return None
    return resolved if resolved.is_file() else None


class LoadTextNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        input_dir = Path(folder_paths.get_input_directory()).resolve()
        files = []
        for directory, subdirs, names in os.walk(input_dir):
            parent = Path(directory)
            # Skip linked directories, including Windows junctions.
            subdirs[:] = [name for name in subdirs if (parent / name).resolve() == parent / name]
            for name in names:
                path = parent / name
                if _input_text_file(input_dir, path) is not None:
                    files.append(path.relative_to(input_dir).as_posix())

        return io.Schema(
            node_id="LoadText",
            display_name="Load Text",
            category="text",
            description="Load a UTF-8 .txt file from the input directory.",
            inputs=[io.Combo.Input("file", options=sorted(files))],
            outputs=[io.String.Output(display_name="text")],
        )

    @staticmethod
    def _file_path(file: str) -> Path:
        input_dir = Path(folder_paths.get_input_directory())
        path = _input_text_file(input_dir, input_dir / file)
        if path is None:
            raise ValueError(f"Invalid input text file: {file!r}")
        return path

    @classmethod
    def execute(cls, file) -> io.NodeOutput:
        with cls._file_path(file).open(encoding="utf-8-sig", newline="") as stream:
            return io.NodeOutput(stream.read())

    @classmethod
    def fingerprint_inputs(cls, file):
        digest = hashlib.sha256()
        with cls._file_path(file).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


class SaveTextNode(io.ComfyNode):
    """Save text content to .txt, .md, or .json."""

    FORMAT_EXTENSIONS = {
        "txt": "txt",
        "csv": "csv",
        "md": "md",
        "json": "json",
    }

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveText",
            search_aliases=["save text", "write text", "export text"],
            display_name="Save Text",
            category="text",
            description="Save text content to a file in the output directory.",
            inputs=[
                io.String.Input("text", force_input=True),
                io.String.Input("filename_prefix", default="ComfyUI"),
                io.Combo.Input("format", options=list(cls.FORMAT_EXTENSIONS), default="txt"),
            ],
            outputs=[io.String.Output(display_name="text")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text, filename_prefix, format):
        extension = cls.FORMAT_EXTENSIONS.get(format)
        if extension is None:
            raise ValueError(f"Unsupported text format: {format!r}")

        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix,
            folder_paths.get_output_directory(),
            1,
            1,
        )

        file = f"{filename}_{counter:05}.{extension}"
        filepath = os.path.join(full_output_folder, file)

        if extension == "json":
            # tries to pretty print otherwise saves normally
            try:
                data = json.loads(text)
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(text)
        else:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)

        return io.NodeOutput(
            text,
            ui={
                "text": (text,),
                "files": [
                    ui.SavedResult(file, subfolder, io.FolderType.output)
                ]
            }
        )

class TextExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            LoadTextNode,
            SaveTextNode
        ]

async def comfy_entrypoint() -> TextExtension:
    return TextExtension()
