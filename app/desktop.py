"""Interfaz de escritorio para el clasificador de surtidores."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from app.config import settings
from app.services.catalog import load_catalog, merge_entry, remove_entry, save_catalog
from app.schemas import PredictionResponse
from app.services.inference import ClassifierService, ModelNotLoadedError


class DesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Clasificador de Surtidores")
        self.root.geometry("640x520")
        self.root.resizable(False, False)

        self._service: Optional[ClassifierService] = None
        self._photo: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        self._load_model()

    def _build_ui(self) -> None:
        toolbar = tk.Frame(self.root, pady=10)
        toolbar.pack(fill=tk.X)
        load_button = tk.Button(toolbar, text="Seleccionar imagen", command=self._on_select_image)
        load_button.pack(side=tk.LEFT, padx=10)

        catalog_button = tk.Button(toolbar, text="Administrar catálogo", command=self._open_catalog_editor)
        catalog_button.pack(side=tk.LEFT, padx=10)

        self.status_label = tk.Label(toolbar, text="Modelo: no cargado", fg="red")
        self.status_label.pack(side=tk.LEFT)

        preview_container = tk.Frame(self.root, padx=20, pady=20)
        preview_container.pack(fill=tk.BOTH, expand=True)

        self.preview_canvas = tk.Label(preview_container, relief=tk.SUNKEN, width=400, height=300)
        self.preview_canvas.pack()

        self.result_text = tk.Label(
            self.root,
            text="Selecciona una imagen para clasificar",
            font=("Segoe UI", 12),
            wraplength=560,
            justify=tk.LEFT,
            pady=10,
        )
        self.result_text.pack()

    def _load_model(self) -> None:
        try:
            self._service = ClassifierService.from_disk()
        except FileNotFoundError:
            self.status_label.config(text="Modelo: no encontrado", fg="red")
            messagebox.showwarning(
                "Modelo no disponible",
                "No se encontraron los artefactos del modelo. Ejecuta 'python train.py' para generarlos.",
            )
        except Exception as exc:  # pragma: no cover - ruta defensiva
            self.status_label.config(text="Modelo: error", fg="red")
            messagebox.showerror("Error", f"No se pudo cargar el modelo: {exc}")
        else:
            self.status_label.config(text="Modelo: listo", fg="green")

    def _on_select_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[
                ("Imágenes", "*.jpg;*.jpeg;*.png;*.webp;*.bmp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not file_path:
            return

        if self._service is None:
            messagebox.showerror("Modelo no cargado", "Genera el modelo antes de realizar predicciones.")
            return

        try:
            with Path(file_path).open("rb") as fh:
                image_bytes = fh.read()
            prediction = self._service.predict_image(image_bytes)
        except FileNotFoundError:
            messagebox.showerror("Archivo no encontrado", "No se pudo leer la imagen seleccionada.")
            return
        except ModelNotLoadedError as exc:
            messagebox.showerror("Modelo no disponible", str(exc))
            return
        except Exception as exc:  # pragma: no cover - ruta defensiva
            messagebox.showerror("Error", f"No se pudo clasificar la imagen: {exc}")
            return

        self._update_preview(image_bytes)
        self._update_result(prediction)

    def _update_preview(self, data: bytes) -> None:
        image = Image.open(io.BytesIO(data))
        image.thumbnail((400, 300))
        self._photo = ImageTk.PhotoImage(image)
        self.preview_canvas.config(image=self._photo)

    def _update_result(self, prediction: PredictionResponse) -> None:
        similar = ", ".join(prediction.similar_labels or []) or "N/A"
        description = prediction.description or "Sin descripción"
        display = prediction.display_name or prediction.label
        self.result_text.config(
            text=(
                f"Tipo detectado: {display}\n"
                f"Confianza: {prediction.confidence:.2%}\n"
                f"Descripción: {description}\n"
                f"Similares: {similar}"
            )
        )

    def _open_catalog_editor(self) -> None:
        if self._service is None:
            messagebox.showwarning(
                "Modelo no cargado",
                "Podrás editar el catálogo, pero el modelo no reflejará los cambios hasta que lo entrenes.",
            )

        CatalogEditor(self.root, self._service)


def launch_desktop_app() -> None:
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()


class CatalogEditor(tk.Toplevel):
    def __init__(self, master: tk.Misc, service: ClassifierService | None) -> None:
        super().__init__(master)
        self.title("Catálogo de surtidores")
        self.geometry("720x420")
        self.resizable(False, False)

        self._service = service
        self._catalog_path = settings.catalog_path
        loaded_entries = load_catalog(self._catalog_path)
        if not loaded_entries and self._service is not None:
            loaded_entries = self._service.get_catalog()
        self._entries: list[dict[str, Any]] = loaded_entries or []

        self._build_ui()
        self._populate_list()

    def _build_ui(self) -> None:
        container = tk.Frame(self, padx=15, pady=15)
        container.pack(fill=tk.BOTH, expand=True)

        list_frame = tk.Frame(container)
        list_frame.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(list_frame, text="Tipos registrados").pack()
        self.listbox = tk.Listbox(list_frame, width=25, height=15)
        self.listbox.pack(side=tk.LEFT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        form_frame = tk.Frame(container, padx=15)
        form_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(form_frame, text="Identificador (label)").grid(row=0, column=0, sticky=tk.W)
        self.entry_label = tk.Entry(form_frame, width=40)
        self.entry_label.grid(row=1, column=0, sticky=tk.EW, pady=(0, 10))

        tk.Label(form_frame, text="Nombre para mostrar").grid(row=2, column=0, sticky=tk.W)
        self.entry_display = tk.Entry(form_frame, width=40)
        self.entry_display.grid(row=3, column=0, sticky=tk.EW, pady=(0, 10))

        tk.Label(form_frame, text="Descripción").grid(row=4, column=0, sticky=tk.W)
        self.text_description = tk.Text(form_frame, height=4, width=50)
        self.text_description.grid(row=5, column=0, sticky=tk.EW, pady=(0, 10))

        tk.Label(form_frame, text="Ejemplos (una URL por línea)").grid(row=6, column=0, sticky=tk.W)
        self.text_examples = tk.Text(form_frame, height=4, width=50)
        self.text_examples.grid(row=7, column=0, sticky=tk.EW, pady=(0, 10))

        buttons_frame = tk.Frame(form_frame, pady=10)
        buttons_frame.grid(row=8, column=0, sticky=tk.E)

        tk.Button(buttons_frame, text="Nuevo", command=self._on_new).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons_frame, text="Guardar", command=self._on_save).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons_frame, text="Eliminar", command=self._on_delete).pack(side=tk.LEFT, padx=5)

    def _populate_list(self) -> None:
        self.listbox.delete(0, tk.END)
        for entry in sorted(self._entries, key=lambda item: item.get("label", "")):
            self.listbox.insert(tk.END, entry.get("label", ""))

    def _current_entry(self) -> dict[str, Any] | None:
        selection = self.listbox.curselection()
        if not selection:
            return None
        label = self.listbox.get(selection[0])
        for entry in self._entries:
            if entry.get("label") == label:
                return entry
        return None

    def _on_select(self, _: tk.Event | None) -> None:
        entry = self._current_entry()
        if entry is None:
            return
        self._load_entry(entry)

    def _load_entry(self, entry: dict[str, Any]) -> None:
        self.entry_label.delete(0, tk.END)
        self.entry_label.insert(0, entry.get("label", ""))

        self.entry_display.delete(0, tk.END)
        self.entry_display.insert(0, entry.get("display_name", ""))

        self.text_description.delete("1.0", tk.END)
        self.text_description.insert(tk.END, entry.get("description", ""))

        self.text_examples.delete("1.0", tk.END)
        examples = entry.get("examples", []) or []
        self.text_examples.insert(tk.END, "\n".join(examples))

    def _on_new(self) -> None:
        self.listbox.selection_clear(0, tk.END)
        self.entry_label.delete(0, tk.END)
        self.entry_display.delete(0, tk.END)
        self.text_description.delete("1.0", tk.END)
        self.text_examples.delete("1.0", tk.END)
        self.entry_label.focus_set()

    def _on_save(self) -> None:
        label = self.entry_label.get().strip()
        if not label:
            messagebox.showerror("Etiqueta requerida", "Debes indicar un identificador (label).")
            return

        if self._service is not None:
            existing_labels = {item.get("label") for item in self._service.get_catalog()}
        else:
            existing_labels = {item.get("label") for item in self._entries}
        is_new_label = label not in existing_labels

        display = self.entry_display.get().strip() or label
        description = self.text_description.get("1.0", tk.END).strip()
        examples = [line.strip() for line in self.text_examples.get("1.0", tk.END).splitlines() if line.strip()]

        entry: dict[str, Any] = {
            "label": label,
            "display_name": display,
        }
        if description:
            entry["description"] = description
        if examples:
            entry["examples"] = examples

        self._entries = merge_entry(self._entries, entry)
        save_catalog(self._entries, self._catalog_path)
        if self._service is not None:
            self._service.reload_catalog()

        self._populate_list()
        for idx, value in enumerate(self.listbox.get(0, tk.END)):
            if value == label:
                self.listbox.selection_set(idx)
                break

        if is_new_label:
            messagebox.showinfo(
                "Etiqueta nueva",
                "Se registró una nueva etiqueta. Recuerda reentrenar el modelo para que pueda reconocerla.",
            )
        else:
            messagebox.showinfo("Catálogo actualizado", "Los datos del proveedor se guardaron correctamente.")

    def _on_delete(self) -> None:
        entry = self._current_entry()
        if entry is None:
            messagebox.showerror("Selecciona un proveedor", "Debes elegir un elemento de la lista para eliminarlo.")
            return

        label = entry.get("label")
        if not label:
            return

        confirm = messagebox.askyesno(
            "Confirmar eliminación",
            f"¿Eliminar el proveedor '{label}' del catálogo? Esta acción no se puede deshacer.",
        )
        if not confirm:
            return

        try:
            self._entries = remove_entry(self._entries, label)
        except KeyError:
            messagebox.showerror("No encontrado", "La etiqueta seleccionada no existe en el catálogo actual.")
            return

        save_catalog(self._entries, self._catalog_path)
        if self._service is not None:
            self._service.reload_catalog()
        self._populate_list()
        self._on_new()
        messagebox.showinfo("Proveedor eliminado", "El catálogo se actualizó correctamente.")

