from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5 import NavigationToolbar2QT as NavigationToolbar
from PyQt5.QtCore import QLocale, Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QPushButton,
    QLineEdit,
    QDoubleSpinBox,
    QSpinBox,
    QLabel,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QHeaderView,
    QRadioButton,
    QComboBox,
    QMenu,
)

from lcm_app.tess.threads import PhaseFoldThread
from tess_util import KVW_HALF, KVW_HALVES, KVW_WINDOW, best_kvw_half, eclipse_duration, eclipse_minima, eclipse_profile

BJD_OFFSET = 2457000


class MinimaMixin:
    """
    Minima tab: Kwee-van Woerden times of individual or stacked eclipses, collected sector by sector, with the
    profile of the selected one or the whole light curve with every minimum marked, and export. The KvW window is the one with the smallest O-C scatter over all sectors.
    Expects host to provide: time/flux, loaded_sector, best_t0_display/best_period_display, t0_input/period_input, _info.
    """

    def _init_minima_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout()

        ephemeris_group = QGroupBox("Ephemeris")
        ephemeris_layout = QHBoxLayout()
        self.minima_t0_input = QLineEdit()
        self.minima_t0_input.setPlaceholderText("BJD or BTJD")
        self.minima_period_input = QLineEdit()
        self.minima_period_input.setPlaceholderText("days")
        for field in (self.minima_t0_input, self.minima_period_input):
            field.setMinimumWidth(150)
        from_phase_button = QPushButton("From Phase Fold")
        from_phase_button.clicked.connect(self.minima_ephemeris_from_phase)
        ephemeris_layout.addWidget(QLabel("T0:"))
        ephemeris_layout.addWidget(self.minima_t0_input)
        ephemeris_layout.addWidget(QLabel("Period:"))
        ephemeris_layout.addWidget(self.minima_period_input)
        ephemeris_layout.addWidget(from_phase_button)
        ephemeris_group.setLayout(ephemeris_layout)

        settings_group = QGroupBox("Minimum")
        settings_layout = QHBoxLayout()
        self.minima_kind_combo = QComboBox()
        self.minima_kind_combo.addItems(["Primary", "Primary + secondary"])
        self.minima_phase_input = QDoubleSpinBox()
        self.minima_phase_input.setRange(0.001, 0.999)
        self.minima_phase_input.setDecimals(3)
        self.minima_phase_input.setValue(0.5)
        self.minima_phase_input.setEnabled(False)
        self.minima_phase_input.setToolTip("Phase of the secondary minimum: 0.5 for circular orbits")
        self.minima_kind_combo.currentIndexChanged.connect(lambda i: self.minima_phase_input.setEnabled(i == 1))
        self.minima_duration_input = QDoubleSpinBox()
        self.minima_duration_input.setRange(0, 5000)
        self.minima_duration_input.setDecimals(1)
        self.minima_duration_input.setSpecialValueText("auto")
        self.minima_duration_input.setToolTip("First-to-last contact duration. At zero it is estimated from the light curve")
        self.minima_group_input = QSpinBox()
        self.minima_group_input.setRange(1, 100)
        self.minima_group_input.setToolTip("1 times every eclipse; larger values time stacks of consecutive eclipses")
        for spin in (self.minima_phase_input, self.minima_duration_input):
            spin.setLocale(QLocale(QLocale.English))
        settings_layout.addWidget(QLabel("Minima:"))
        settings_layout.addWidget(self.minima_kind_combo)
        settings_layout.addWidget(QLabel("Secondary phase:"))
        settings_layout.addWidget(self.minima_phase_input)
        settings_layout.addWidget(QLabel("Duration [min]:"))
        settings_layout.addWidget(self.minima_duration_input)
        settings_layout.addWidget(QLabel("Eclipses per stack:"))
        settings_layout.addWidget(self.minima_group_input)
        settings_group.setLayout(settings_layout)

        controls = QHBoxLayout()
        for group, stretch in ((ephemeris_group, 3), (settings_group, 4)):
            group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
            controls.addWidget(group, stretch)
        layout.addLayout(controls)

        buttons = QHBoxLayout()
        self.minima_compute_button = QPushButton("Compute Minima")
        self.minima_compute_button.clicked.connect(self.compute_minima)
        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.clear_minima)
        save_button = QPushButton("Save Minima")
        save_menu = QMenu(save_button)
        save_menu.addAction("All sectors in one file…", lambda: self.save_minima(per_sector=False))
        save_menu.addAction("One file per sector…", lambda: self.save_minima(per_sector=True))
        save_button.setMenu(save_menu)
        buttons.addWidget(self.minima_compute_button, 2)
        buttons.addWidget(clear_button, 1)
        buttons.addWidget(save_button, 2)
        layout.addLayout(buttons)

        self.minima_tree = QTreeWidget()
        self.minima_tree.setHeaderLabels(["BJD-TDB", "± [s]", "Eclipses"])
        self.minima_tree.setUniformRowHeights(True)
        self.minima_tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.minima_tree.header().setDefaultAlignment(Qt.AlignRight)
        self.minima_tree.currentItemChanged.connect(lambda item, _: self.show_minimum(item))

        self.figure_minima = Figure()
        self.canvas_minima = FigureCanvas(self.figure_minima)
        plot_layout = QVBoxLayout()
        plot_layout.addWidget(self.canvas_minima, 1)
        self.minima_profile_radio = QRadioButton("Profile")
        self.minima_profile_radio.setChecked(True)
        self.minima_profile_radio.toggled.connect(lambda _: self.show_minimum(self.minima_tree.currentItem()))
        toolbar_row = QHBoxLayout()
        toolbar_row.addWidget(NavigationToolbar(self.canvas_minima, self))
        toolbar_row.addStretch()
        toolbar_row.addWidget(self.minima_profile_radio)
        toolbar_row.addWidget(QRadioButton("Light curve"))
        plot_layout.addLayout(toolbar_row)

        results = QHBoxLayout()
        results.addWidget(self.minima_tree, 1)
        results.addLayout(plot_layout, 2)
        layout.addLayout(results, 1)

        self.minima_sets = {}  # (sector, phase) -> light curve, ephemeris and the minima at every KvW half-width
        self.minima_half = {}  # phase -> chosen index into KVW_HALVES
        self.minima_lc_key = None  # sector whose light curve is drawn, so a new selection only moves the marker
        tab.setLayout(layout)
        return tab

    def minima_ephemeris_from_phase(self):
        """Copy the ephemeris found or entered in the Phase Fold tab."""
        for t0, period in ((self.best_t0_display.text(), self.best_period_display.text()),
                           (self.t0_input.text(), self.period_input.text())):
            try:
                float(t0), float(period)
            except ValueError:
                continue
            self.minima_t0_input.setText(t0.strip())
            self.minima_period_input.setText(period.strip())
            return
        QMessageBox.warning(self, "Warning", "No ephemeris in the Phase Fold tab yet.")

    def compute_minima(self):
        """Time the minima of the loaded sector at every KvW half-width in the background."""
        try:
            t0, period = float(self.minima_t0_input.text()), float(self.minima_period_input.text())
        except ValueError:
            QMessageBox.warning(self, "Warning", "Enter T0 and period first.")
            return
        if self.time is None or self.time.size == 0:
            QMessageBox.warning(self, "Warning", "No light curve loaded.")
            return

        t0 = t0 - BJD_OFFSET if t0 > 2400000 else t0  # full BJD, possibly before TESS
        phases = [0.0] + ([round(self.minima_phase_input.value(), 3)] if self.minima_kind_combo.currentIndex() == 1 else [])
        time, flux, group, sector = self.time, self.flux, self.minima_group_input.value(), self.loaded_sector
        entries = {p: dict(time=time, flux=flux, t0=t0 + p * period, period=period,
                           duration=self.minima_duration_input.value() / 1440 or eclipse_duration(time, flux, t0 + p * period, period))
                   for p in phases}

        self.minima_compute_button.setEnabled(False)
        self.minima_compute_button.setText("Computing…")
        self.minima_thread = PhaseFoldThread(lambda t, f: {
            p: [eclipse_minima(t, f, e["t0"], period, e["duration"], group, h) for h in KVW_HALVES] for p, e in entries.items()},
            time, flux)
        self.minima_thread.resultReady.connect(lambda results: self._on_minima_ready(
            sector, {p: dict(entries[p], results=r) for p, r in results.items()}))
        self.minima_thread.error.connect(lambda message: QMessageBox.critical(self, "Error", message))
        self.minima_thread.finished.connect(lambda: (self.minima_compute_button.setEnabled(True),
                                                     self.minima_compute_button.setText("Compute Minima")))
        self.minima_thread.start()

    def _on_minima_ready(self, sector, entries):
        """Store the sector's minima of each phase, refill the table and report what was timed."""
        if all(len(m) == 0 for entry in entries.values() for m, *_ in entry["results"]):
            QMessageBox.warning(self, "Warning", "No minimum could be timed; check the ephemeris and duration.")
            return
        lines = [self._add_minima((sector, phase), entry) for phase, entry in entries.items()]
        self._fill_minima_tree(sector)
        self._info(f"Sector {sector}: " + "; ".join(lines), 10000)

    def _add_minima(self, key, entry):
        """Store one phase's minima if any were timed and choose the KvW window again for that phase; returns a summary."""
        sector, phase = key
        name = "secondary" if phase else "primary"
        if all(len(m) == 0 for m, *_ in entry["results"]):
            return f"no {name} minimum could be timed"
        self.minima_sets[key] = entry
        best = best_kvw_half([[m for m, *_ in e["results"]] for (_, p), e in self.minima_sets.items() if p == phase])
        self.minima_half[phase] = KVW_HALVES.index(KVW_HALF) if best is None else best

        half = KVW_HALVES[self.minima_half[phase]]
        minima, _, skipped = entry["results"][self.minima_half[phase]]
        reasons = [r for _, r in skipped]
        counts = ", ".join(f"{reasons.count(r)} {r}" for r in dict.fromkeys(reasons)) or "none"
        how = "default, too few minima to choose" if best is None else "chosen from the O-C scatter"
        return (f"{len(minima)} {name} minima timed, not timed: {counts}, "
                f"KvW window ±{half:g} × {entry['duration'] * 1440:.0f} min ({how})")

    def _fill_minima_tree(self, current):
        """One collapsible group per sector and phase, untimed eclipses in gray among the minima; the groups of the
        current sector are expanded and the first row selected."""
        self.minima_lc_key = None
        self.minima_tree.clear()
        for key in sorted(self.minima_sets):
            sector, phase = key
            entry = self.minima_sets[key]
            half = KVW_HALVES[self.minima_half[phase]]
            minima, _, skipped = entry["results"][self.minima_half[phase]]
            title = f"Sector {sector}" + (f", secondary (phase {phase:g})" if phase else "")
            group = QTreeWidgetItem([f"{title}   {len(minima)} minima · {len(skipped)} not timed · "
                                     f"window ±{half * entry['duration'] * 1440:.0f} min"])
            self.minima_tree.addTopLevelItem(group)
            group.setFirstColumnSpanned(True)
            rows = [(t_min, [f"{t_min + BJD_OFFSET:.6f}", f"{err * 86400:.1f}", f"{n:.0f}"], "timed", row)
                    for row, (_, t_min, err, n) in enumerate(minima)]
            rows += [(entry["t0"] + e * entry["period"], [f"{entry['t0'] + e * entry['period'] + BJD_OFFSET:.6f}", reason, ""],
                      "skipped", e) for e, reason in skipped]
            for _, texts, kind, index in sorted(rows, key=lambda r: r[0]):
                item = QTreeWidgetItem(texts)
                item.setData(0, Qt.UserRole, (key, kind, index))
                for col in range(3):
                    item.setTextAlignment(col, Qt.AlignRight)
                    if kind == "skipped":
                        item.setForeground(col, QColor("gray"))
                group.addChild(item)
            group.setExpanded(sector == current)
            if sector == current and self.minima_tree.currentItem() is None and group.childCount():
                self.minima_tree.setCurrentItem(group.child(0))

    def show_minimum(self, item):
        """Profile of the selected row: the minimum with its mirror image about the measured time, which overlap when
        the timing is right, or the raw data of an untimed eclipse; in light-curve view the selection is marked instead."""
        if item is None or item.data(0, Qt.UserRole) is None:
            return
        key, kind, index = item.data(0, Qt.UserRole)
        entry = self.minima_sets[key]
        t0, period, duration = entry["t0"], entry["period"], entry["duration"]
        half = KVW_HALVES[self.minima_half[key[1]]]
        minima, members, _ = entry["results"][self.minima_half[key[1]]]
        t_sel = minima[index, 1] if kind == "timed" else t0 + index * period
        if not self.minima_profile_radio.isChecked():
            self._show_minima_light_curve(key, t_sel)
            return

        self.minima_lc_key = None
        self.figure_minima.clear()
        ax = self.figure_minima.gca()
        if kind == "timed":
            epoch = minima[index, 0]
            tt, ff, _ = eclipse_profile(entry["time"], entry["flux"], t0, period, members[index], t_sel - (t0 + epoch * period), duration)
            ax.axvspan(-half * duration * 1440, half * duration * 1440, color="0.93", zorder=0)
            ax.plot(-tt * 1440, ff, ".", color="tab:orange", markersize=4, alpha=0.6, label="mirrored")
            ax.plot(tt * 1440, ff, ".", color="tab:blue", markersize=4, label="data")
            ax.axvline(0, color="tab:red", lw=1)
            ax.set_xlabel("minutes from minimum")
            ax.set_ylabel("normalized flux")
            ax.legend(fontsize=8, loc="lower right")
        else:
            near = np.abs(entry["time"] - t_sel) < KVW_WINDOW * duration
            ax.plot((entry["time"][near] - t_sel) * 1440, entry["flux"][near], ".", color="0.4", markersize=4)
            ax.axvline(0, color="tab:orange", ls="--", lw=1)
            ax.set_xlabel("minutes from predicted minimum")
            ax.set_ylabel("flux")
        self.figure_minima.tight_layout()
        self.canvas_minima.draw_idle()

    def _show_minima_light_curve(self, key, t_sel):
        """The sector's light curve with timed minima in red, untimed eclipses dashed or dotted, and the selection in black."""
        if self.minima_lc_key == key:
            self.minima_lc_marker.set_xdata([t_sel, t_sel])
            self.canvas_minima.draw_idle()
            return
        entry = self.minima_sets[key]
        minima, _, skipped = entry["results"][self.minima_half[key[1]]]
        self.figure_minima.clear()
        ax = self.figure_minima.gca()
        on_x = ax.get_xaxis_transform()
        ax.plot(entry["time"], entry["flux"], ".", color="tab:blue", markersize=1.5)
        ax.vlines(minima[:, 1], 0, 1, transform=on_x, color="tab:red", lw=0.8, alpha=0.7, label="timed")
        for reason, style in (("KvW failed", dict(color="tab:orange", ls="--")), ("partial coverage", dict(color="0.5", ls=":")),
                              ("too few for a stack", dict(color="0.5", ls="-."))):
            times = [entry["t0"] + e * entry["period"] for e, r in skipped if r == reason]
            if times:
                ax.vlines(times, 0, 1, transform=on_x, lw=1, label=reason, **style)
        self.minima_lc_marker = ax.axvline(t_sel, color="black", lw=1.6)
        ax.set_xlabel(f"BJD-TDB − {BJD_OFFSET}")
        ax.set_ylabel("flux")
        ax.legend(fontsize=8, loc="lower right")
        self.figure_minima.tight_layout()
        self.minima_lc_key = key
        self.canvas_minima.draw_idle()

    def minima_rows(self):
        """BTJD time, error (d), sector and phase of every collected minimum at the chosen windows, in time order."""
        rows = [(t_min, err, sector, phase)
                for (sector, phase), entry in self.minima_sets.items()
                for _, t_min, err, _ in entry["results"][self.minima_half[phase]][0]]
        return np.array(sorted(rows)).reshape(-1, 4)

    def clear_minima(self):
        self.minima_sets.clear()
        self.minima_half.clear()
        self.minima_lc_key = None
        self.minima_tree.clear()
        self.figure_minima.clear()
        self.canvas_minima.draw_idle()

    def save_minima(self, per_sector):
        """Tab-delimited BJD-TDB, error in days, sector and phase of all collected minima, in one file or one per
        sector named after the chosen file with _S<sector> appended."""
        rows = self.minima_rows()
        if len(rows) == 0:
            QMessageBox.warning(self, "Warning", "Compute minima first.")
            return
        file_name, _ = QFileDialog.getSaveFileName(self, "Save Minima", "", "Text Files (*.txt)")
        if not file_name:
            return
        rows[:, 0] += BJD_OFFSET
        base = Path(file_name).with_suffix(".txt")
        parts = {base.with_name(f"{base.stem}_S{s:.0f}.txt"): rows[rows[:, 2] == s] for s in np.unique(rows[:, 2])} \
            if per_sector else {base: rows}
        for path, part in parts.items():
            np.savetxt(path, part, fmt=["%.6f", "%.6f", "%d", "%.3f"], delimiter="\t",
                       header="BJD-TDB\terror\tsector\tphase", comments="")
        self._info(f"{len(rows)} minima saved in {len(parts)} file{'s' if len(parts) > 1 else ''}.")
