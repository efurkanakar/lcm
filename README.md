<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
</head>
<body>

<h1>lcm: A Multi-Module Program for Photometric Data Analysis and Planning</h1>

<p><strong>lcm</strong> is a scientific software developed for the visualization and interpretation of photometric light curves, integrating multiple observational analysis tools into a user-friendly structure. The program includes modules for TESS space telescope data analysis, ground-based observation assessment using AstroImageJ (AIJ) outputs, and an astronomical observation planning system based on ephemeris data. It is designed to assist both in analyzing existing data and planning future observations.</p>

<h2>Main Features</h2>
<ul>
  <li>Visualization of photometric light curves from TESS and ground-based telescopes</li>
  <li>Automatic identification and marking of primary and secondary minima on light curves</li>
  <li>Calculation of signal-to-noise ratios (SNR), source and background counts, and exposure diagnostics</li>
  <li>Outlier detection and removal using statistical methods (Sigma Clipping, Boxplot, Chauvenet's criterion)</li>
  <li>Normalization and detrending of light curves using polynomial fits</li>
  <li>Manual and automated phase folding using Gaussian Mixture Models, Fourier analysis, cubic spline interpolation, and Lomb-Scargle periodogram</li>
  <li>Observation planning with altitude-time plots and Moon angular separation visualizations</li>
  <li>Quick access to SIMBAD for star name resolution and basic astrophysical data</li>
</ul>

<h2>Installation and Updates</h2>
<p>With git:</p>
<pre>git clone https://github.com/efurkanakar/lcm.git
cd lcm
pip install -r requirements.txt
python create_shortcut.py</pre>
<p>The last command is optional. It adds lcm to the applications menu, and on Windows also to the desktop, so it opens without a terminal. Without it, start lcm with <code>python lcm.py</code>.</p>
<p>To update, run these in the lcm folder; the shortcut keeps working:</p>
<pre>git pull
pip install -r requirements.txt</pre>
<p>If you downloaded a ZIP instead, extract the new one over the same folder and run the <code>pip</code> command. If the folder moves, run <code>python create_shortcut.py</code> again.</p>

<h2>Modules</h2>

<h3>1. Photometric Observation Analysis Module</h3>
<p>This module processes measurement files reduced with AstroImageJ (AIJ). Users must upload the measurement file (.csv/.xls) and may optionally provide a file containing predicted minima. The light curve is visualized with overlays showing the signal-to-noise ratio (SNR), source/background counts, and exposure time for each observation. A dedicated diagnostics section helps identify ideal exposure and count values.</p>
The software currently visualizes minimum times based on EEST (Eastern European Summer Time), with conversion applied to match local time. Future updates will include configurable time zones.</p>
<p>Additionally, the module calculates the angular separation between the target and the Moon at the beginning and end of the observation, providing further insights for planning and evaluation.</p>


<h3>2. TESS Analysis Module</h3>
<p>This module queries whether a target has been observed by the TESS space telescope and retrieves data across available sectors. The user is presented with a categorized list of observations based on cadence: 20s and 120s short/long cadence data, as well as Full Frame Images (FFIs) with exposures of 158.4s, 475.2s, and 1425.6s. Quality flags can be applied to filter the data. Users may visualize light curves, identify and remove outliers (using manual and automatic techniques), and apply polynomial detrending up to the 4th degree.</p>
<p>The phase folding section enables both manual entry of reference time and period, as well as automatic detection using techniques such as Lomb-Scargle periodograms, Gaussian Mixture Models, Fourier analysis, and cubic spline interpolation.</p>

<ul>
  <li><strong>Star names:</strong> Names you searched before are suggested in gray as you type. Right, End or Tab accepts the suggestion, pressing Tab again moves to the next match, Esc hides it, and Up in the empty box fills in the last star.</li>
  <li><strong>Detrending:</strong> The flux is divided by the trend. "Exclude eclipses from fit" leaves eclipses out of the polynomial fit, and the plot shows the scatter around the eclipses with and without them; lower is better.</li>
  <li><strong>Minima (beta):</strong> Times eclipses with the Kwee-van Woerden method. Enter the ephemeris or take it with "From Phase Fold", then press "Compute Minima". The minima of several sectors are collected in one table; the plot shows the profile of the selected minimum or the whole light curve with the minima marked.</li>
  <li><strong>O−C (beta):</strong> Plots the collected minima against a reference ephemeris, with every minimum faint and the mean of each sector bold.</li>
</ul>
<p>Beta tabs are still being tested; check their results before publishing them.</p>

<h3>3. Kepler and K2 Module</h3>
<p>Search a star by name, or by its KIC (Kepler) or EPIC (K2) number, then choose the cadence and the quarter or campaign. Outlier removal, detrending and phase folding work on the downloaded data. "Filter Data" keeps only points without quality flags.</p>
<p>In K2 Campaign 6 short-cadence files, good data after day 2395.3 (BJD − 2454833) carry the Earth-point flag, so lcm ignores that one flag there. PDCSAP flux stops at the same time because of a processing bug described in the <a href="https://keplergo.github.io/KeplerScienceWebsite/k2-data-release-notes.html">K2 Data Release Notes</a>; use SAP flux for the whole campaign.</p>

<p>TESS, Kepler and K2 light curves are downloaded from the public AWS archive and kept on disk, so opening them again needs no second download. The folder can be changed under Settings → Download Folder.</p>

<h3>4. Astronomical Observation Planning Module</h3>
<p>This module calculates the observability of target stars for a given date and observatory location. Observers can manually input ephemeris data or load from a formatted file. Ephemeris files are dynamically parsed and searchable by star name. For each target, the tool uses the reference minimum and period to compute the times of primary and secondary minima on the selected date.</p>
<p>The module dynamically generates altitude-time plots, taking twilight times into account. The azimuth position of the target is visualized using a color bar, aiding in the interpretation of sky position and angular separation from the Moon. Observatory locations can be manually saved and reused across sessions. The graph also includes the exact timing of predicted minima, shown in hour format for observation planning.</p>

<h2>Input Requirements</h2>
<ul>
  <li><strong>Light Curve Data File (.dat):</strong> A file with three columns in the following order: BJD-TDB, flux, and flux error. Its filename must follow the format <code>YYYYMMDD_StarName_Telescope_Filter_LC</code>.  
    For example: <code>20240101_DD-CrB_T100_u_LC.dat</code>.  
  </li>
  <li><strong>AIJ Measurement File:</strong> The measurement file exported from AstroImageJ. Must match the name of the .dat file (excluding the extension).</li>
  <li><strong>Minima File (Optional):</strong> A .txt file where each line contains:
    <pre>Minimum Time [BJD]    Min Type (1 or 2)    Uncertainty [days]</pre>
  </li>
  <li><strong>Ephemeris File:</strong> A list of target names with associated reference minima times and orbital periods. This information can be entered manually or imported from a file.</li>
  <li><strong>Observatory Location:</strong> Can be selected from predefined observatory templates or entered manually.</li>
</ul>


<h2>License</h2>
<p>This software is released under the <strong>Apache License 2.0</strong>. Please refer to the LICENSE file for detailed terms of use.</p>

</body>

<p>Coded by <strong>Furkan Akar</strong></p>
<p>If you have any questions, suggestions, or feedback, feel free to contact me at:  
  <a href="mailto:efurkanakar@gmail.com">efurkanakar@gmail.com</a>
</p>

</html>
