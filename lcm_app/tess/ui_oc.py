import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5 import NavigationToolbar2QT as NavigationToolbar
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QPushButton,
    QLineEdit,
    QLabel,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
)

BJD_OFFSET = 2457000


class OCMixin:
    """
    O-C tab: the minima collected in the Minima tab against a reference ephemeris, plotted and exported.
    Expects host to provide: minima_rows(), minima_t0_input/minima_period_input, _info.
    """

    def _init_oc_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout()

        reference_group = QGroupBox("Reference ephemeris")
        reference_layout = QHBoxLayout()
        self.oc_t0_input = QLineEdit()
        self.oc_t0_input.setPlaceholderText("BJD or BTJD; empty uses the Minima tab")
        self.oc_period_input = QLineEdit()
        self.oc_period_input.setPlaceholderText("days")
        reference_layout.addWidget(QLabel("T0:"))
        reference_layout.addWidget(self.oc_t0_input)
        reference_layout.addWidget(QLabel("Period:"))
        reference_layout.addWidget(self.oc_period_input)
        reference_group.setLayout(reference_layout)

        reference_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        layout.addWidget(reference_group)

        buttons = QHBoxLayout()
        for text, slot in (("Plot O−C", self.plot_oc), ("Save O−C", self.save_oc)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)

        self.figure_oc = Figure()
        self.canvas_oc = FigureCanvas(self.figure_oc)
        layout.addWidget(self.canvas_oc, 1)
        layout.addWidget(NavigationToolbar(self.canvas_oc, self))

        tab.setLayout(layout)
        return tab

    def _oc_data(self):
        """Minima rows, cycle numbers and O-C (d) against the reference ephemeris, which defaults to the Minima tab's."""
        if not self.oc_t0_input.text().strip():
            self.oc_t0_input.setText(self.minima_t0_input.text().strip())
            self.oc_period_input.setText(self.minima_period_input.text().strip())
        t0, period = float(self.oc_t0_input.text()), float(self.oc_period_input.text())
        t0 = t0 - BJD_OFFSET if t0 > 2400000 else t0  # full BJD, possibly before TESS
        rows = self.minima_rows()
        time, phase = rows[:, 0], rows[:, 3]
        cycle = np.round((time - t0) / period - phase) + phase
        return rows, cycle, time - (t0 + cycle * period)

    def plot_oc(self):
        """O-C of all minima against the reference ephemeris, every minimum faint and each sector's weighted mean bold."""
        if len(self.minima_rows()) == 0:
            QMessageBox.warning(self, "Warning", "Compute minima in the Minima tab first.")
            return
        try:
            rows, _, oc = self._oc_data()
        except ValueError:
            QMessageBox.warning(self, "Warning", "Enter the reference T0 and period.")
            return
        time, err, sector, phase = rows.T

        self.figure_oc.clear()
        ax = self.figure_oc.gca()
        colors = {s: f"C{i % 10}" for i, s in enumerate(np.unique(sector))}
        for s, p in sorted(set(zip(sector, phase))):
            sel = (sector == s) & (phase == p)
            face = colors[s] if p == 0 else "white"  # secondary minima open
            ax.errorbar(time[sel], oc[sel] * 86400, err[sel] * 86400, fmt="o", color=colors[s], mfc=face,
                        markersize=3, alpha=0.3, elinewidth=0.8)
            w = err[sel] ** -2
            ax.errorbar(np.mean(time[sel]), np.sum(w * oc[sel]) / w.sum() * 86400, w.sum() ** -0.5 * 86400, fmt="o",
                        color=colors[s], mfc=face, mec="black" if p == 0 else colors[s], mew=1.5, markersize=8, capsize=3, zorder=3,
                        label=f"S{s:.0f}" + (f" ({p:g})" if p else ""))
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel(f"BJD-TDB − {BJD_OFFSET}")
        ax.set_ylabel("O − C [s]")
        ax.legend(fontsize=8, ncol=2)
        self.figure_oc.tight_layout()
        self.canvas_oc.draw_idle()

    def save_oc(self):
        """Tab-delimited BJD-TDB, cycle, O-C and error in days, and sector of all minima against the reference ephemeris."""
        try:
            rows, cycle, oc = self._oc_data()
        except ValueError:
            QMessageBox.warning(self, "Warning", "Enter the reference T0 and period.")
            return
        if len(rows) == 0:
            QMessageBox.warning(self, "Warning", "Compute minima first.")
            return
        file_name, _ = QFileDialog.getSaveFileName(self, "Save O−C", "", "Text Files (*.txt)")
        if not file_name:
            return
        table = np.column_stack([rows[:, 0] + BJD_OFFSET, cycle, oc, rows[:, 1], rows[:, 2]])
        np.savetxt(file_name, table, fmt=["%.6f", "%.3f", "%.6f", "%.6f", "%d"], delimiter="\t",
                   header="BJD-TDB\tcycle\tO-C\terror\tsector", comments="")
        self._info(f"{len(rows)} O−C values saved.")
