from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
import image_loader as il
import reconstruction as rc

# ==========================================
# COLORS AND PROJECT SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "reconstruction_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#101827"
CARD = "#1B293B"
CARD_LIGHT = "#24364A"
ACCENT = "#48D6C5"
ACCENT_DARK = "#167F7A"
ORANGE = "#F4A261"
TEXT = "#F1F5F9"
MUTED = "#91A6B8"
BORDER = "#304257"
SUCCESS = "#5AD6A0"
ERROR = "#FF7777"


# ==========================================
# GUI APPLICATION
# ==========================================

class VisualArchaeologistGUI:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "Visual Archaeologist | Reconstruction Studio"
        )

        self.root.geometry("1180x850")
        self.root.minsize(850, 650)
        self.root.configure(bg=BG)

        self.selected_paths = []
        self.preview_images = []

        self.status = tk.StringVar(
            value="Ready to reconstruct"
        )

        self.accuracy = tk.StringVar(
            value="Accuracy: Not available"
        )

        self.create_styles()
        self.create_interface()

    # ==========================================
    # STYLES
    # ==========================================

    def create_styles(self):

        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "Modern.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(16, 10),
            background=ACCENT_DARK,
            foreground=TEXT,
            borderwidth=0
        )

        style.map(
            "Modern.TButton",
            background=[
                ("active", ACCENT),
                ("disabled", "#435365")
            ],
            foreground=[
                ("active", BG),
                ("disabled", MUTED)
            ]
        )

        style.configure(
            "Secondary.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 9),
            background=CARD_LIGHT,
            foreground=TEXT,
            borderwidth=0
        )

        style.map(
            "Secondary.TButton",
            background=[
                ("active", BORDER)
            ]
        )

        style.configure(
            "Reconstruct.TButton",
            font=("Segoe UI", 12, "bold"),
            padding=(20, 12),
            background="#D98542",
            foreground="#FFFFFF",
            borderwidth=0
        )

        style.map(
            "Reconstruct.TButton",
            background=[
                ("active", ORANGE),
                ("disabled", "#435365")
            ]
        )

    # ==========================================
    # SCROLLABLE MAIN INTERFACE
    # ==========================================

    def create_interface(self):

        # Main canvas

        self.canvas = tk.Canvas(
            self.root,
            bg=BG,
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            self.root,
            orient="vertical",
            command=self.canvas.yview
        )

        self.canvas.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        # Content frame

        main = tk.Frame(
            self.canvas,
            bg=BG
        )

        self.canvas_window = self.canvas.create_window(
            (0, 0),
            window=main,
            anchor="nw"
        )

        main.bind(
            "<Configure>",
            self.update_scroll_region
        )

        self.canvas.bind(
            "<Configure>",
            self.resize_canvas_content
        )

        self.canvas.bind_all(
            "<MouseWheel>",
            self.on_mousewheel
        )

        main.configure(
            bg=BG
        )

        content = tk.Frame(
            main,
            bg=BG
        )

        content.pack(
            fill="both",
            expand=True,
            padx=28,
            pady=16
        )

        # HEADER

        header = tk.Frame(content, bg=BG)
        header.pack(fill="x", pady=(0, 12))

        tk.Label(
            header,
            text="◈",
            font=("Segoe UI", 32, "bold"),
            fg=ACCENT,
            bg=BG
        ).pack(side="left", padx=(0, 12))

        title_frame = tk.Frame(header, bg=BG)
        title_frame.pack(side="left")

        tk.Label(
            title_frame,
            text="VISUAL ARCHAEOLOGIST",
            font=("Segoe UI", 20, "bold"),
            fg=TEXT,
            bg=BG
        ).pack(anchor="w")

        tk.Label(
            title_frame,
            text="IMAGE RECONSTRUCTION STUDIO",
            font=("Segoe UI", 9, "bold"),
            fg=MUTED,
            bg=BG
        ).pack(anchor="w", pady=(2, 0))

        self.ready_label = tk.Label(
            header,
            text="●  READY",
            font=("Segoe UI", 10, "bold"),
            fg=SUCCESS,
            bg=CARD,
            padx=14,
            pady=8
        )

        self.ready_label.pack(side="right", pady=5)

        # HERO SECTION

        hero = tk.Frame(
            content,
            bg=CARD,
            padx=22,
            pady=14,
            highlightbackground=BORDER,
            highlightthickness=1
        )

        hero.pack(fill="x", pady=(0, 12))

        tk.Label(
            hero,
            text="Rebuild the past.",
            font=("Segoe UI", 23, "bold"),
            fg=TEXT,
            bg=CARD
        ).pack(anchor="w")

        tk.Label(
            hero,
            text=(
                "Upload 16 shuffled image fragments and let "
                "computer vision reconstruct the original image."
            ),
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=CARD,
            wraplength=850,
            justify="left"
        ).pack(anchor="w", pady=(4, 9))

        badges = tk.Frame(hero, bg=CARD)
        badges.pack(anchor="w")

        self.make_badge(
            badges,
            "16 FRAGMENTS",
            ACCENT
        ).pack(side="left", padx=(0, 8))

        self.make_badge(
            badges,
            "AUTOMATIC PROCESSING",
            ORANGE
        ).pack(side="left")

        # UPLOAD SECTION

        upload_card = tk.Frame(
            content,
            bg=CARD,
            padx=18,
            pady=12,
            highlightbackground=BORDER,
            highlightthickness=1
        )

        upload_card.pack(fill="x", pady=(0, 12))

        tk.Label(
            upload_card,
            text="01  |  UPLOAD FRAGMENTS",
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT,
            bg=CARD
        ).pack(anchor="w", pady=(0, 7))

        tk.Label(
            upload_card,
            text="Select exactly 16 separate image fragments.",
            font=("Segoe UI", 10),
            fg=TEXT,
            bg=CARD
        ).pack(anchor="w", pady=(0, 10))

        buttons = tk.Frame(upload_card, bg=CARD)
        buttons.pack(fill="x")

        self.upload_button = ttk.Button(
            buttons,
            text="＋  Select 16 Images",
            style="Modern.TButton",
            command=self.upload_pieces
        )

        self.upload_button.pack(
            side="left",
            padx=(0, 9)
        )

        self.clear_button = ttk.Button(
            buttons,
            text="Clear Selection",
            style="Secondary.TButton",
            command=self.clear_selection
        )

        self.clear_button.pack(side="left")

        self.file_label = tk.Label(
            upload_card,
            text="No images selected yet",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=CARD
        )

        self.file_label.pack(
            anchor="w",
            pady=(9, 0)
        )

        # RECONSTRUCTION SECTION

        action_frame = tk.Frame(content, bg=BG)

        action_frame.pack(
            fill="x",
            pady=(0, 12)
        )

        tk.Label(
            action_frame,
            text="02  |  RECONSTRUCTION",
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT,
            bg=BG
        ).pack(anchor="w", pady=(0, 6))

        self.run_button = ttk.Button(
            action_frame,
            text="✦  Reconstruct Image",
            style="Reconstruct.TButton",
            command=self.run_reconstruction
        )

        self.run_button.pack(fill="x")

        self.accuracy_label = tk.Label(
            action_frame,
            textvariable=self.accuracy,
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG
        )

        self.accuracy_label.pack(
            anchor="w",
            pady=(6, 0)
        )

        # RESULTS HEADING

        preview_heading = tk.Frame(content, bg=BG)

        preview_heading.pack(
            fill="x",
            pady=(0, 7)
        )

        tk.Label(
            preview_heading,
            text="03  |  RESULTS",
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT,
            bg=BG
        ).pack(side="left")

        tk.Label(
            preview_heading,
            text="INPUT  →  OUTPUT",
            font=("Segoe UI", 8, "bold"),
            fg=MUTED,
            bg=BG
        ).pack(side="right")

        # PREVIEW BOXES

        preview_frame = tk.Frame(
            content,
            bg=BG,
            height=310
        )

        preview_frame.pack(
            fill="x",
            pady=(0, 12)
        )

        preview_frame.pack_propagate(False)

        preview_frame.columnconfigure(0, weight=1)
        preview_frame.columnconfigure(1, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_labels = {}

        self.create_preview_panel(
            preview_frame,
            0,
            "input",
            "Uploaded Fragments",
            "Original uploaded pieces"
        )

        self.create_preview_panel(
            preview_frame,
            1,
            "result",
            "Reconstructed Image",
            "Your final result will appear here"
        )

        # STATUS BAR

        status_frame = tk.Frame(
            content,
            bg=CARD,
            padx=12,
            pady=9
        )

        status_frame.pack(
            fill="x",
            pady=(0, 5)
        )

        tk.Label(
            status_frame,
            text="●",
            font=("Arial", 10),
            fg=ACCENT,
            bg=CARD
        ).pack(side="left", padx=(0, 8))

        tk.Label(
            status_frame,
            textvariable=self.status,
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=CARD,
            anchor="w"
        ).pack(
            side="left",
            fill="x",
            expand=True
        )

        tk.Label(
            status_frame,
            text="COMPUTER VISION PROJECT",
            font=("Segoe UI", 8, "bold"),
            fg="#62758A",
            bg=CARD
        ).pack(side="right")

    # ==========================================
    # SCROLL HELPERS
    # ==========================================

    def update_scroll_region(self, event=None):

        self.canvas.configure(
            scrollregion=self.canvas.bbox("all")
        )

    def resize_canvas_content(self, event):

        self.canvas.itemconfigure(
            self.canvas_window,
            width=event.width
        )

    def on_mousewheel(self, event):

        self.canvas.yview_scroll(
            int(-1 * (event.delta / 120)),
            "units"
        )

    # ==========================================
    # UI HELPERS
    # ==========================================

    def make_badge(self, parent, text, color):

        return tk.Label(
            parent,
            text=text,
            font=("Segoe UI", 8, "bold"),
            fg=color,
            bg=CARD_LIGHT,
            padx=10,
            pady=5
        )

    def create_preview_panel(
        self,
        parent,
        column,
        key,
        title,
        description
    ):

        panel = tk.Frame(
            parent,
            bg=CARD,
            padx=12,
            pady=12,
            highlightbackground=BORDER,
            highlightthickness=1
        )

        panel.grid(
            row=0,
            column=column,
            sticky="nsew",
            padx=6,
            pady=3
        )

        tk.Label(
            panel,
            text=title,
            font=("Segoe UI", 11, "bold"),
            fg=TEXT,
            bg=CARD
        ).pack(anchor="w")

        tk.Label(
            panel,
            text=description,
            font=("Segoe UI", 8),
            fg=MUTED,
            bg=CARD
        ).pack(
            anchor="w",
            pady=(3, 8)
        )

        image_area = tk.Frame(
            panel,
            bg="#121F30",
            height=245,
            highlightbackground=BORDER,
            highlightthickness=1
        )

        image_area.pack(
            fill="both",
            expand=True
        )

        image_area.pack_propagate(False)

        image_label = tk.Label(
            image_area,
            text="No image to display",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg="#121F30",
            justify="center",
            anchor="center"
        )

        image_label.pack(
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )

        self.preview_labels[key] = image_label

    # ==========================================
    # UPLOAD IMAGES
    # ==========================================

    def upload_pieces(self):

        file_paths = filedialog.askopenfilenames(
            title="Select 16 Image Fragments",
            filetypes=[
                (
                    "Image Files",
                    "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"
                ),
                ("All Files", "*.*")
            ]
        )

        if not file_paths:
            return

        if len(file_paths) != rc.N:

            messagebox.showerror(
                "Invalid Number of Images",
                f"Please select exactly {rc.N} fragments.\n"
                f"You selected {len(file_paths)}."
            )

            return

        self.selected_paths = [
            Path(path) for path in file_paths
        ]

        self.file_label.config(
            text=f"✓  {len(self.selected_paths)} fragments selected",
            fg=SUCCESS
        )

        self.accuracy.set(
            "Accuracy: Not available"
        )

        self.clear_previews()

        self.status.set(
            "Images selected. Ready for reconstruction."
        )

        self.ready_label.config(
            text="●  IMAGES LOADED",
            fg=ACCENT
        )

        self.show_uploaded_preview()

    # ==========================================
    # LOAD AND VALIDATE IMAGES
    # ==========================================

    def load_pieces(self):

        if len(self.selected_paths) != rc.N:

            raise ValueError(
                f"Please select exactly {rc.N} images."
            )

        pieces = []

        for path in self.selected_paths:

            image = il.load_image(path)
            pieces.append(image)

        pieces = rc.validate_piece_dimensions(pieces)

        return pieces

    # ==========================================
    # INPUT PREVIEW
    # ==========================================

    def create_piece_preview(self, pieces):

        rows = []

        for row in range(rc.GRID):

            row_pieces = pieces[
                row * rc.GRID:(row + 1) * rc.GRID
            ]

            rows.append(
                cv2.hconcat(row_pieces)
            )

        return cv2.vconcat(rows)

    def show_uploaded_preview(self):

        try:

            pieces = self.load_pieces()

            preview = self.create_piece_preview(pieces)

            self.show_image(
                "input",
                preview
            )

        except Exception as error:

            self.clear_previews()

            self.status.set(
                "Could not display uploaded fragments."
            )

            messagebox.showerror(
                "Image Error",
                str(error)
            )

    # ==========================================
    # DISPLAY IMAGES
    # ==========================================

    def show_image(self, key, image):

        if image is None:
            return

        if image.ndim == 2:

            display_image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2RGB
            )

        else:

            display_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

        pil_image = Image.fromarray(display_image)

        # Preview-only scaling.
        # Original images and reconstructed output stay unchanged.

        pil_image.thumbnail((520, 225))

        photo = ImageTk.PhotoImage(pil_image)

        self.preview_labels[key].config(
            image=photo,
            text=""
        )

        self.preview_labels[key].image = photo

        self.preview_images.append(photo)

    def clear_previews(self):

        self.preview_images.clear()

        for label in self.preview_labels.values():

            label.config(
                image="",
                text="No image to display",
                fg=MUTED
            )

            label.image = None

    # ==========================================
    # CLEAR SELECTION
    # ==========================================

    def clear_selection(self):

        self.selected_paths = []

        self.file_label.config(
            text="No images selected yet",
            fg=MUTED
        )

        self.accuracy.set(
            "Accuracy: Not available"
        )

        self.clear_previews()

        self.status.set(
            "Selection cleared. Ready for new images."
        )

        self.ready_label.config(
            text="●  READY",
            fg=SUCCESS
        )

    # ==========================================
    # RECONSTRUCTION
    # ==========================================

    def run_reconstruction(self):

        if len(self.selected_paths) != rc.N:

            messagebox.showwarning(
                "Missing Images",
                "Please select exactly 16 fragments first."
            )

            return

        self.run_button.configure(state="disabled")
        self.upload_button.configure(state="disabled")
        self.clear_button.configure(state="disabled")

        self.status.set(
            "Reconstruction in progress. Please wait..."
        )

        self.ready_label.config(
            text="●  PROCESSING",
            fg=ORANGE
        )

        self.root.update_idletasks()

        try:

            # 1. Load uploaded pieces

            pieces = self.load_pieces()

            # 2. Run reconstruction pipeline

            grid, reconstructed_image, accuracy = (
                rc.reconstruct_from_pieces(
                    pieces,
                    gt=None
                )
            )

            # 3. Save reconstructed image

            output_path = (
                OUTPUT_DIR / "reconstructed_image.png"
            )

            if not cv2.imwrite(
                str(output_path),
                reconstructed_image
            ):

                raise IOError(
                    "Could not save reconstructed image."
                )

            # 4. Display results

            self.clear_previews()

            input_preview = self.create_piece_preview(
                pieces
            )

            self.show_image(
                "input",
                input_preview
            )

            self.show_image(
                "result",
                reconstructed_image
            )

            self.accuracy.set(
                "Accuracy: Not available (no ground truth)"
            )

            self.status.set(
                f"Completed successfully! Saved to: {output_path}"
            )

            self.ready_label.config(
                text="●  COMPLETED",
                fg=SUCCESS
            )

            messagebox.showinfo(
                "Reconstruction Complete",
                "Your image has been reconstructed successfully!\n\n"
                f"Saved at:\n{output_path}"
            )

        except Exception as error:

            self.status.set(
                "Reconstruction failed. Please check the input."
            )

            self.ready_label.config(
                text="●  ERROR",
                fg=ERROR
            )

            messagebox.showerror(
                "Reconstruction Error",
                str(error)
            )

        finally:

            self.run_button.configure(
                state="normal"
            )

            self.upload_button.configure(
                state="normal"
            )

            self.clear_button.configure(
                state="normal"
            )


# ==========================================
# RUN APPLICATION
# ==========================================

def main():

    root = tk.Tk()

    app = VisualArchaeologistGUI(root)

    root.mainloop()


if __name__ == "__main__":
    main()
