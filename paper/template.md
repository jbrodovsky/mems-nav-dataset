# MEMS-Nav: {{TotalHours}} hours of smartphone inertial, GNSS, barometric and magnetic recordings from road vehicles

James Brodovsky and Philip Dames

Dataset version 1.0.0

## Abstract

Research on navigation without, or with degraded, satellite positioning needs long recordings from low-cost inertial sensors, because the errors that matter grow over minutes to hours rather than seconds. Most public navigation datasets are instead short, collected on a campus or in a city, and built around cameras or lidar. MEMS-Nav contains {{RawRecordings}} drives recorded with the Sensor Logger application on {{Devices}} smartphone models (Google Pixel, Samsung Galaxy and Apple iPhone) between {{RawFirst}} and {{RawLast}} in the north-eastern United States, mostly at highway speed. The first and last few kilometres of every drive are removed, because many drives start or end at a residence. The raw release keeps every sensor stream at the rate the phone delivered it, typically about 100 Hz for the accelerometer, gyroscope, magnetometer, operating-system gravity and attitude, and about 1 Hz for GNSS. The processed release cuts the recordings at inertial dropouts into {{Trajectories}} synchronized trajectories at 10 Hz, totalling {{TotalHours}} h and {{TotalKm}} km (median {{MedianHours}} h and {{MedianKm}} km), with {{Fixes}} GNSS fixes left at their native rate and never interpolated. Each trajectory ships with cropped relief, free-air gravity anomaly and magnetic anomaly grids. The data are described per device, per channel and per trajectory, together with three properties of phone sensors that matter to anyone attempting map-based aiding: the receiver's advertised accuracies, a gravity vector whose norm the operating system holds at a device constant, and a magnetometer dominated by the vehicle's own field. The open-source simulator strapdown-rs replays every trajectory and can withhold or corrupt the GNSS fixes, and reference baselines are reported for an extended Kalman filter, an unscented Kalman filter and a Rao-Blackwellized particle filter. With every fix, the two Kalman filters agree with the recorded GNSS track to a median horizontal RMSE of {{EkfFullMedian}} m (extended) and {{UkfFullMedian}} m (unscented). With one corrupted fix per minute, the median grows to {{EkfDegradedMedian}} m and {{UkfDegradedMedian}} m. The reference position is the phone's own GNSS solution, not an independent ground truth.

## Introduction

An inertial navigation system integrates angular rate and specific force to propagate position, velocity and attitude, and its error grows without bound unless an external measurement corrects it (Groves 2013). In most vehicles that correction is GNSS. Interference, spoofing and plain unavailability can remove or corrupt it (Miralles et al. 2020), which has driven interest in alternative position sources such as gravity and magnetic anomaly maps (Canciani and Raquet 2016, 2017; Wu et al. 2017). Developing and comparing such methods requires recordings in which the inertial error has time to grow. With consumer MEMS sensors that means drives of tens of minutes to hours, and for map-based aiding it also means distances long enough to cross map features. The public grids used here have cells of 1 arc-minute for the free-air gravity anomaly and 3 arc-minutes for the magnetic anomaly, about 1.9 and 5.6 km (Sandwell et al. 2021; Lesur et al. 2016).

Existing datasets fit this need poorly. Vehicle and robot datasets such as KITTI (Geiger et al. 2013), Oxford RobotCar (Maddern et al. 2017), the Ford campus set (Pandey, McBride, and Eustice 2011), the DARPA Urban Challenge set (Huang et al. 2010), KAIST Urban (Jeong et al. 2019) and NCLT (Carlevaris-Bianco, Ushani, and Eustice 2016) pair navigation-grade inertial or GNSS/INS references with cameras and lidar, and they are recorded on campuses or in cities. Aerial and handheld visual–inertial sets (Burri et al. 2016; Schubert et al. 2018; Delmerico et al. 2019; Nguyen et al. 2022; Ramezani et al. 2020) last minutes. Smartphone datasets exist, but they target other problems: raw GNSS measurements for precise positioning (Fu, Khider, and Diggelen 2020), or pedestrian inertial odometry (Herath, Yan, and Furukawa 2020). Inertial datasets for autonomous platforms (Shurin et al. 2022; Yampolsky et al. 2024) are built around dedicated inertial units. To our knowledge, no public dataset combines hours-long road drives, consumer phone inertial sensors from several manufacturers, barometer and magnetometer streams, and a ready-made way to impose controlled GNSS degradation.

An earlier version of MEMS-Nav was released as a preprint and a GitHub repository with 17 trajectories at about 1 Hz (Brodovsky and Dames 2025), and parts of it were used to evaluate anomaly-aided filters (Brodovsky and Dames 2026b, 2026a). This release supersedes it. It adds the raw recordings at their delivered rates, {{Trajectories}} trajectories in place of 17, a 10 Hz processed form, per-device and per-channel documentation, map tiles for every trajectory, reference baselines under a specified degradation scenario, and a characterization of the phone channels that explains why they bring no measurable benefit when used as anomaly measurements (Brodovsky 2026).

## The dataset at a glance

**Table 1.** What the dataset contains and where to get it.

|  |  |
|:--|:--|
| Raw recordings | {{RawRecordings}}, from {{RawFirst}} to {{RawLast}}; every sensor at the rate the phone delivered it |
| Trajectories | {{Trajectories}}, synchronized at 10 Hz; {{TotalHours}} h and {{TotalKm}} km |
| Phones | {{Devices}} models: Google Pixel 6a, Pixel 9 Pro and Pixel 9 Pro XL; Samsung SM-S921U; Apple iPhone 12 mini and iPhone 13 mini |
| Sensors | Accelerometer, gyroscope, magnetometer, barometer, GNSS fixes, and the operating system's gravity and attitude estimates |
| Maps | Relief, free-air gravity anomaly and magnetic anomaly around each trajectory |
| Baselines | Three filters, with every GNSS fix and with one corrupted fix per minute |
| Area | Public roads in the north-eastern United States |
| Formats | CSV, NetCDF (maps), JSON (segmentation manifest), TOML (benchmark scenarios) |
| Position reference | The phone's own GNSS. There is no independent ground truth ([Limitations](#limitations)) |
| Data | Zenodo, **TODO: Zenodo DOI**, CC BY 4.0 |
| Code | <https://github.com/jbrodovsky/mems-nav-dataset>, MIT |

Table 1 summarizes the dataset. It is meant for work such as the following.

- **Inertial error over long outages.** Single trajectories last up to {{MaxHours}} h or cover up to {{MaxKm}} km, so the error of consumer sensors can be studied over minutes to hours.
- **Comparisons between phones.** Android phones and iPhones were recorded with the same application and are processed into one column layout.
- **Other processing.** The raw streams are kept, with the uncalibrated ones where the phone provided them, so nobody has to inherit our resampling, synchronization or calibration.
- **Repeatable GNSS degradation.** The open-source simulator strapdown-rs (Brodovsky 2026) replays every trajectory. It can withhold GNSS fixes or corrupt them from a seeded configuration file, and [Replay, degradation and baselines](#replay-degradation-and-baselines) gives baselines to compare with.

It is *not* suited to gravity or magnetic anomaly navigation from the phones' own sensors, although it includes the maps. [The operating-system gravity vector](#the-operating-system-gravity-vector) and [The magnetometer](#the-magnetometer) show why.

## What is in it

The dataset has three tiers: the raw recordings as the phones exported them, apart from what is removed for privacy ([Privacy](#privacy)), the processed trajectories that most users will start from, and the map tiles and benchmark material that accompany the processed trajectories. Table 2 summarizes the recordings by device and Figure 1 shows where they were made.

### Repository layout

The Zenodo record **TODO: Zenodo DOI** holds one zip archive per tier, plus a `MANIFEST.json` giving every archive's size and MD5 checksum. The companion package `memsnav` (<https://github.com/jbrodovsky/mems-nav-dataset>) downloads them, verifies the checksums and unpacks them: `memsnav fetch all --dest data` produces the directories named below.

- `raw_<recording>.zip`, unpacking to `raw/<recording>/`: one archive per recording, named by its UTC start time as `YYYY-MM-DD_hh-mm-ss`. All {{UtcNamed}} directory names match the epoch timestamp stored in their `Metadata.csv`. Each directory holds the Sensor Logger CSV exports ([Raw recordings](#raw-recordings)).
- `processed.zip`, unpacking to `processed/`: the {{Trajectories}} synchronized 10 Hz trajectories as `<trajectory>.csv` ([Processed trajectories](#processed-trajectories)), a street-map preview of each, and `segments.json`. A trajectory cut from a recording that had to be split carries a suffix `_A`, `_B`, … in time order. `segments.json` is the segmentation manifest. It has one entry per recording or segment, giving the source recording, the start and end time in seconds from the start of the recording, the row count, and whether the segment was kept or why it was rejected.
- `maps.zip`, unpacking beside the trajectories in `processed/`: three map tiles for each trajectory, named after it with `_relief.nc`, `_gravity.nc` or `_magnetic.nc` at the end, and cropped to each trajectory ([Map tiles](#map-tiles)). They sit beside the trajectories because that is where the strapdown-rs simulator looks for them.
- `benchmark.zip`, unpacking to `benchmark/`: the scenario configurations and the per-trajectory error summaries behind Table 5.

**Table 2.** Recordings by device, as identified in each recording's `Metadata.csv`. *Rec.* counts raw recordings and *Traj.* counts processed trajectories; hours and distance are those of the processed trajectories. *GNSS file* is the raw file that the processed GNSS columns are taken from: `LocationGps` is Android's GNSS-only provider and `Location` is the platform's fused location service. The SM-A146U made only the recording that contains no sensor data.

{{table:devices}}

![Map of the GNSS tracks](figures/fig_tracks.png)

**Figure 1.** GNSS tracks of the {{Trajectories}} processed trajectories, colored by device family, over the 15 arc-second relief tiles that accompany them (darker is higher).

### Raw recordings

There are {{RawRecordings}} raw recordings, made between {{RawFirst}} and {{RawLast}} with Sensor Logger versions 1.18.0 to 1.48.0 (Choi 2025). Together they hold {{RawGB}} GB in about {{RawRowsMillion}} million rows and span {{RawHours}} h of wall-clock time. One recording (`2025-06-13_14-55-15`) contains no sensor data. Every sensor file has the columns `time`, the UTC epoch time in nanoseconds, and `seconds_elapsed`, the time since the recording started, followed by its measured quantities. Three-axis sensors give `x`, `y` and `z` in the phone's body frame as reported by the operating system. `Metadata.csv` records the device model, platform, application version, the list of enabled sensors, their requested sampling interval in milliseconds, and whether Sensor Logger's cross-platform unit standardization was on.

The files present depend on the platform and the application version. `2025-06-08_20-39-13` holds location only: its inertial streams stopped after 147 s, in the part that is removed for privacy. The other recordings with data have `Gyroscope`, `Accelerometer`, `Gravity`, `Magnetometer`, `Orientation` and `Location`. Android recordings add `TotalAcceleration` (specific force including gravity). Recordings from 2025 onward add `GyroscopeUncalibrated`, `AccelerometerUncalibrated`, `MagnetometerUncalibrated` and `Compass`. Pixel recordings add the separate GNSS (`LocationGps`) and network (`LocationNetwork`) location providers, and Pixel 9 Pro recordings also add `GameOrientation` and `GeomagneticOrientation`. On both platforms `Accelerometer` is linear acceleration, with gravity removed. `Orientation` keeps the frame of the phone that wrote it. Its quaternion rotates body axes into east-north-up on Android phones, as in the processed files ([Processed trajectories](#processed-trajectories)), but into north-west-up on iPhones (Choi 2025), so the raw yaw of an iPhone is the heading of its *x* axis. In `2025-06-25_10-24-35`, the only iPhone recording made with the unit standardization off, yaw, pitch and the accelerometer and gravity files also have the opposite sign to those of the other recordings. {{NoBaroRecordings}} iPhone recordings ({{NoBaroHours}} h) have no barometer data and are released in raw form only. Table 3 lists the median sampling rate of each channel by device family, measured from the timestamps.

**Table 3.** Sensor channels. Rates are the median, over the recordings of each device family that enter the processed set, of each recording's median sampling rate (Hz) in the raw files; every channel is resampled to 10 Hz in the processed files. Sensor Logger requested a 10 ms interval for all inertial channels and left the barometer and location at their defaults. (a) On iOS, where there is no `TotalAcceleration`, specific force is formed as `Accelerometer` plus `Gravity`. (b) `Location` where `LocationGps` is absent (Table 2). Column names are abbreviated; [Processed trajectories](#processed-trajectories) lists them in full with their units.

{{table:channels}}

### Processed trajectories

The {{Trajectories}} processed trajectories hold {{Rows}} rows at 10 Hz. Table 4 lists them. They last from {{MinHours}} h to {{MaxHours}} h and cover {{MinKm}} km to {{MaxKm}} km, for {{TotalHours}} h and {{TotalKm}} km in total. The median GNSS speed is {{MedianSpeed}} km/h, so most of the driving is on highways. Each file has the following columns.

- `time`: ISO 8601 timestamp in UTC, at the end of the 0.1 s bin that the row's sensor values are averaged over.
- `latitude`, `longitude` (degrees, WGS84), `altitude` (m, as reported by the location service), `speed` (m/s), `bearing` (degrees from north), and the receiver's reported `horizontalAccuracy` (m), `verticalAccuracy` (m), `speedAccuracy` (m/s) and `bearingAccuracy` (degrees). Each fix is stored unaveraged in the row whose `time` is nearest the time it was taken; these columns are empty in every other row.
- `acc_x`, `acc_y`, `acc_z`: specific force in the body frame (m/s²), including gravity, so that a phone at rest reads about +9.8 m/s² along its upward axis.
- `gyro_x`, `gyro_y`, `gyro_z`: angular rate (rad/s), as calibrated by the operating system.
- `mag_x`, `mag_y`, `mag_z`: magnetic flux density (µT), with the operating system's hard-iron correction applied ([The magnetometer](#the-magnetometer)).
- `grav_x`, `grav_y`, `grav_z`: the operating system's fused gravity estimate (m/s²; [The operating-system gravity vector](#the-operating-system-gravity-vector)).
- `qw`, `qx`, `qy`, `qz` and `roll`, `pitch`, `yaw` (rad): the operating system's fused attitude, in one frame for all phones, as defined below.
- `pressure` (hPa) and `relativeAltitude` (m, change since the recording began, derived from pressure).

The GNSS columns hold {{Fixes}} fixes, a median of {{MedianFixRate}} fixes per second per trajectory, and they are never interpolated: in about nine rows out of ten they are empty. The inertial columns are complete in every row. iOS phones deliver pressure at about 1 Hz, so on those trajectories only a median of {{IosBaroFraction}}% of rows carry a pressure value.

The attitude quaternion `q` is scalar first and has unit length. It rotates vectors from the phone's body axes into a local east-north-up frame, `v_enu = R(q) v_body`. Because `q` and `-q` are the same attitude, its sign can change between rows. The angles describe the same rotation, `R = Rz(-yaw) Rx(-pitch) Ry(roll)`. Yaw is thus the heading of the phone's *y* axis (its top edge), clockwise from north, pitch is negative when that edge is raised, and roll is positive when the right edge is lowered. Near a pitch of ±90°, as in many of the recordings, roll and yaw are not separately defined, and the quaternion should be used instead. North is magnetic north on Android phones and true north on iPhones (Choi 2025), so headings from the two platforms differ by the local magnetic declination.

**Table 4.** The processed trajectories. *Speed* is the median GNSS speed, *Fixes* the number of rows with a GNSS fix, and *Fix rate* the fixes per second of trajectory. σh, σv and σs are the medians of the receiver's reported horizontal, vertical and speed accuracy over those fixes. Distance is the summed great-circle distance between successive fixes.

{{table:trajectories}}

Figure 2 shows one trajectory.

![Speed, height, magnetic field and specific force over one drive](figures/fig_drive.png)

**Figure 2.** One processed trajectory, `2025-07-31_23-36-03` (Pixel 9 Pro). The barometer's relative altitude is shifted to agree with the first GNSS height.

### Map tiles

Each processed trajectory comes with three NetCDF grids cropped to its padded bounding box. Each grid has variables `lat`, `lon` (degrees) and `z`: relief at 15 arc-seconds (m; SRTM15+, Tozer et al. 2019), free-air gravity anomaly at 1 arc-minute (mGal; Sandwell et al. 2021) and magnetic anomaly at 3 arc-minutes (nT; WDMAM, Lesur et al. 2016). They were fetched through the Generic Mapping Tools remote datasets (Wessel et al. 2019), are provided for convenience, and remain subject to their originators' terms.

## How it was made

### Collection

The drives were recorded by the authors and by volunteers (see Acknowledgements) on public roads. The phones ran Sensor Logger (Choi 2025) with the accelerometer, gyroscope, magnetometer, gravity, orientation and barometer sensors enabled, together with location and, where offered, the uncalibrated and compass streams. Every inertial channel was requested at a 10 ms interval. The barometer and location were left at the application's default, which `Metadata.csv` records as an interval of 0. How each phone was held in its vehicle was not recorded, and the dataset includes no external reference receiver. Table 2 lists the devices; Table 3 gives the rates the phones actually delivered, which fall short of the request on some devices (about 56 Hz for the Pixel 6a's inertial channels and about 60 Hz for the Samsung SM-S921U's gyroscope).

### Processing

The raw recordings were converted to the processed trajectories by `memsnav preprocess`, the dataset's own open-source package (<https://github.com/jbrodovsky/mems-nav-dataset>), run at 10 Hz. Its input is the recordings with their starts and ends removed ([Privacy](#privacy)). For each recording the steps are as follows.

1. Load the gyroscope, magnetometer, barometer, gravity, orientation and location files, and reject the recording if any is missing or the gyroscope covers less than 300 s. GNSS is taken from `LocationGps` when the recording has it and otherwise from `Location`.
2. Take specific force from `TotalAcceleration`. Where that file is absent (iOS), add `Gravity` to the linear acceleration in `Accelerometer`.
3. Turn the attitude of iPhones by 90° about the vertical, from their north-west-up frame into the east-north-up frame of Android phones, and compute roll, pitch and yaw from the result ([Processed trajectories](#processed-trajectories)).
4. Outer-join all streams on their UTC timestamps, discard everything before the first GNSS fix, and average into 0.1 s bins, stamping each row with the end of its bin. The quaternions of a bin are given the same sign before they are averaged, and the mean is normalized; roll and yaw are averaged through their sines and cosines. GNSS fixes are not averaged. Each is stored in the row whose timestamp is nearest the time it was taken, and rows without a fix keep empty GNSS columns.
5. Split the result wherever the inertial columns are empty for more than 5 s (the largest gap the strapdown-rs simulator accepts), trim incomplete rows from the ends, and drop any segment shorter than 300 s.
6. Download the three map tiles for the segment's bounding box, padded by a margin, through PyGMT (Wessel et al. 2019).

Of the {{RawRecordings}} recordings, {{UsedRecordings}} yield processed trajectories. `segments.json` records the reasons for the other {{ExcludedRecordings}}. One recording has no sensor data, one has no inertial data, and {{NoBaroRecordings}} have no barometer. One recording was split at inertial dropouts into three kept trajectories (`2025-11-09_17-34-01_A`–`C`).

Bin averaging is a boxcar decimation. It slightly shortens vector quantities whose direction changes within a bin; [The operating-system gravity vector](#the-operating-system-gravity-vector) shows the effect on the gravity norm. Users who need the full rate or a different filter should start from the raw files.

### GNSS quality

Figure 3 shows the distribution of the accuracies the receivers reported. Across trajectories, the median reported horizontal accuracy is {{MedianHacc}} m (trajectory medians range from {{HaccMin}} to {{HaccMax}} m), the median vertical accuracy is {{MedianVacc}} m, and the median speed accuracy is {{MedianSacc}} m/s (Table 4). Some devices report accuracy in a few discrete values, visible as steps in Figure 3, so these figures are better read as the receiver's own coarse quality flag than as calibrated error statistics. The two platforms' location services also disagree on altitude. On {{AltIosCells}} road cells of 0.002° traversed above 15 m/s by both an iPhone and a Pixel 9 Pro, the median of the iPhone's altitude less the Pixel's is {{AltIosMedian}} m (interquartile range {{AltIosLow}} to {{AltIosHigh}} m). A likely cause is that an iPhone in a car can take its fixes from the car's receiver, and then writes a height of 0. The two other Android families agree with the Pixel 9 Pro to within {{AltAndroidMaxOffset}} m. Altitude should therefore not be compared across platforms without care. Over the whole set, {{SentinelTotal}} fixes, all in `2025-07-05_20-59-22`, report a horizontal accuracy of 999 m or more, which marks a fix with no usable accuracy estimate.

![Distributions of the reported accuracy](figures/fig_gnss_accuracy.png)

**Figure 3.** Empirical distribution of the horizontal (a) and vertical (b) accuracy reported with each GNSS fix in the processed trajectories, pooled by device family. Line styles distinguish families in addition to color.

### The operating-system gravity vector

The `Gravity` stream is not an accelerometer measurement. It is the operating system's fused estimate of the gravity direction, and its norm carries no information about local gravity. Figure 4 shows, for every raw sample, how far the norm falls below the largest norm in its recording. In {{GravRawPinnedRecordings}} of the {{UsedRecordings}} recordings that enter the processed set, every raw sample lies within 1 mGal (10⁻⁵ m/s²) of the recording's maximum. That maximum is a device constant: a median of {{GravPixel}} m/s² on the Pixel phones and {{GravSamsungApple}} m/s², standard gravity, on the Samsung SM-S921U and the iPhones. The 10 Hz bin averaging spreads the pinned norm slightly. In the processed files a median trajectory has {{GravTenHzPinnedMedian}}% of its rows within 1 mGal of its maximum, close to the 85% that Brodovsky (2026) reports for the recordings before they were trimmed. Against the free-air anomaly map, the median per-trajectory signal-to-noise ratio of the resulting anomaly measurement is {{SnrGravity}} (best trajectory {{SnrGravityBest}}), below one on every trajectory (Brodovsky 2026). The `grav_*` columns are useful as the operating system's attitude reference, not as a gravimeter.

![Histogram of the gravity norm](figures/fig_gravity_norm.png)

**Figure 4.** Norm of the operating-system gravity vector at the raw rate, expressed as its shortfall from the largest norm in the same recording and pooled by device family. Every family stays within 1 mGal (vertical line) of a fixed value throughout every recording.

### The magnetometer

The `Magnetometer` stream is already hard-iron corrected by the operating system. In the {{HardIronCount}} processed recordings that also contain `MagnetometerUncalibrated`, the difference between the median uncalibrated and median calibrated field ranges from {{HardIronMin}} to {{HardIronMax}} µT in magnitude. The calibrated field is still dominated by the vehicle. The median calibrated intensity of the processed trajectories ranges from {{MagIntensityMin}} to {{MagIntensityMax}} µT, although all of them were recorded within a few hundred kilometres of each other and the geomagnetic field (NOAA NCEI Geomagnetic Modeling Team and British Geological Survey 2024) varies far less over that region. Fitting the heading-dependent pattern of the field leaves a body-fixed horizontal field of 56 µT at the median, larger than the Earth's horizontal field, and vehicle heading explains 57% of the variance of the observed intensity (Brodovsky 2026). The median per-trajectory signal-to-noise ratio of the magnetic anomaly measurement against the WDMAM grid is {{SnrMagnetic}} (best {{SnrMagneticBest}}). The magnetometer direction can still support a heading measurement, but magnetic anomaly navigation from these phones would first need a vehicle calibration that the data do not provide.

### Replay, degradation and baselines

Every processed trajectory can be replayed by the strapdown-rs simulator (Brodovsky 2026), which implements strapdown mechanization in the local-level frame after Groves (2013). The recordings follow the east–north–up convention for specific force ([Processed trajectories](#processed-trajectories)), so the simulator is run with `is_enu = true`; it checks the declared frame against the data and refuses a mismatch. The simulator's GNSS degradation acts at two levels. A scheduler decides which recorded fixes the filter receives: all of them, one every fixed interval, or alternating on and off windows. A fault model then corrupts the delivered fixes, either with first-order autoregressive (AR(1)) noise on position and velocity together with inflated reported covariance (Wang et al. 2022), with a slow drift, or with a step offset during a time window. Every random draw comes from a seeded generator, so a configuration file reproduces a run exactly.

The baselines in Table 5 use two scenarios. With *full* GNSS, every recorded fix is delivered unmodified. With *degraded* GNSS, one fix every 60 s is delivered. It carries AR(1) position error with a steady-state standard deviation of 35 m and a correlation time of 500 s, and AR(1) velocity error of 1.5 m/s with a correlation time of 100 s. The reported standard deviations are scaled by 5, so the measurement covariance grows by 25, and the seed is 42. Three filters were run: a loosely coupled extended Kalman filter (EKF), an unscented Kalman filter (UKF), and a Rao-Blackwellized particle filter (RBPF) after Canciani and Raquet (2017) with 2,000 particles for full and 1,000 for degraded GNSS. All of them ran in version 1 of strapdown-rs, at commit [`98b4d9a`](https://github.com/jbrodovsky/strapdown-rs/tree/98b4d9a4df0d3e801d2e90ce81f3a7dd290c8ebb). The simulator also passes the barometric relative altitude and a magnetometer-derived heading to the filters at its default schedule of one per second. No geophysical measurement was used. Performance is the horizontal great-circle distance between the filter's position and the recorded GNSS fix, evaluated at every recorded fix, including the fixes withheld from the filter. It is summarized per trajectory as a root-mean-square error (RMSE) and then across trajectories.

**Table 5.** Reference baselines: horizontal RMSE against the recorded GNSS track, summarized over trajectories, and the median vertical RMSE. *n* is the number of trajectories on which the run completed. Errors of 10 km or more are given in kilometres.

{{table:benchmark}}

![Horizontal error of every trajectory by filter](figures/fig_errors.png)

**Figure 5.** Horizontal RMSE against the recorded GNSS track, one dot per trajectory. The bars are the medians. The dots are spread vertically only to keep them apart, and the scales of the two panels differ.

Figure 5 shows every trajectory. With full GNSS, the EKF and UKF follow the recorded track to a median horizontal RMSE of {{EkfFullMedian}} m (EKF) and {{UkfFullMedian}} m (UKF). The largest RMSE on any trajectory is {{EkfFullMax}} m (EKF) and {{UkfFullMax}} m (UKF). This agreement mainly shows that the replay and the column conventions are consistent; it is not a measure of absolute accuracy ([Limitations](#limitations)). With degraded GNSS, the median grows to {{EkfDegradedMedian}} m (EKF) and {{UkfDegradedMedian}} m (UKF). That is the regime in which an alternative aiding source has to prove itself, and the baseline that such a source should be compared against. The EKF's largest error by far, in Table 5, is on `2025-07-08_14-12-53`. The RBPF configuration that was used tracks most trajectories well with full GNSS (median {{RbpfFullMedian}} m), although two have an RMSE above 50 m. It diverges in the degraded scenario: its median RMSE is {{RbpfDegradedMedian}} on the {{RbpfDegradedN}} trajectories that completed, and {{RbpfDegradedMissing}} did not complete. It is reported as a configuration that fails, not as a usable baseline. The scenario files and the per-trajectory results are included in the release ([Repository layout](#repository-layout)).

## Limitations

- **No independent reference.** The reference trajectory is the phone's own GNSS solution, with the accuracies of [GNSS quality](#gnss-quality). Nothing in the dataset measures position more accurately than that. Errors computed against it, including those in Table 5, measure agreement with the recorded GNSS track, not absolute error. They are meaningful when the estimate under test is substantially worse than the GNSS, as in GNSS-outage and degradation studies, and lose meaning as the estimate approaches metre level. Attitude and velocity have no reference beyond the operating system's own estimates and the GNSS velocity.
- **Unknown installation.** Lever arms, mounting orientation and any movement of the phone within the vehicle were not recorded, and the body axes are the phone's, not the vehicle's.
- **Opaque on-device processing.** The calibrated inertial streams, the gravity and attitude estimates, the hard-iron correction and the location fixes are all produced by proprietary operating-system and chipset software that differs between devices and changes with software updates. [The operating-system gravity vector](#the-operating-system-gravity-vector) and [The magnetometer](#the-magnetometer) show two consequences: the gravity norm is fixed at a constant, and the calibrated magnetic field still contains the vehicle's field.
- **Attitude frame and heading.** The raw attitude of iPhones is in a north-west-up frame and that of Android phones in an east-north-up frame, a quarter turn apart in heading, so raw attitudes must not be compared across platforms without converting them. The processed files share the east-north-up frame, but north is still true north on iPhones and magnetic north on Android phones ([Processed trajectories](#processed-trajectories)). The headings themselves are poor on both platforms. Compared over 5-minute windows with the acceleration derived from GNSS velocity, they are off by a median of about 50°, and within some drives the error changes by more than 90°. They should not be used as a reference or trusted as a starting heading.
- **Uneven coverage.** The Pixel 9 Pro and Pro XL contribute 14 of the {{Trajectories}} trajectories. All drives are in one region of the north-eastern United States and most are on highways. Urban canyons, tunnels and genuinely jammed or spoofed GNSS are absent; degradation is simulated, not recorded.
- **Platform differences.** Sampling rates differ between devices (Table 3), iPhones deliver pressure at about 1 Hz, and GNSS comes from Android's GNSS-only provider on Pixel phones but from the fused location service elsewhere. Reported altitude is not consistent across platforms ([GNSS quality](#gnss-quality)).
- **Processing choices.** The processed files are bin-averaged to 10 Hz and split at inertial dropouts. Two iPhone recordings without barometer data ({{NoBaroHours}} h) appear only in the raw tier.
- **Drives begin and end on the road.** The first and last few kilometres are removed ([Privacy](#privacy)). Trajectories therefore start with the vehicle under way, usually without a period at rest for initial alignment, and quiet residential streets are under-represented.
- **Baselines are reference points, not tuned results.** The filter configurations in Table 5 were not optimized per trajectory, and the RBPF configuration diverges under the degraded scenario.

## Privacy

Most drives start or end at a residence. The release is therefore prepared as follows.

- `memsnav trim` removes the start and the end of every recording, from all sensors, so that no released position lies within 3 km of where its recording started or ended. The exact cuts depend on a private random key, so that the cuts of several drives do not outline a residence.
- Recordings too short to be cut in this way are withheld. There are two.
- The remaining coordinates and timestamps are unchanged, so the tracks still fit on a street map.
- The device identifier in `Metadata.csv` is replaced by a pseudonym (`device-01`, `device-02`, …) that still distinguishes the phones.
- The names and e-mail addresses that Sensor Logger's study form stored in `StudyMetadata.json` are removed.

The recordings contain no audio or images.

## Availability

The data are on Zenodo (**TODO: Zenodo DOI**) under CC BY 4.0. The map tiles remain subject to their originators' terms ([Map tiles](#map-tiles)). `memsnav`, the scripts that generate every table, figure and number in this paper, and the paper itself are at <https://github.com/jbrodovsky/mems-nav-dataset>. The simulator is at <https://github.com/jbrodovsky/strapdown-rs>. Please cite the Zenodo record.

## Acknowledgements

The authors thank Beth Brodovsky, Jeremy Brodovsky, Monica Brodovsky, Bill Siegl and Alkesh Kumar Srivastava for their help in recording the drives.

## References

- Brodovsky, James. 2026. "Strapdown-Rs: Strapdown Inertial Navigation and GNSS-Degradation Simulation in Rust." Software, <https://github.com/jbrodovsky/strapdown-rs>.
- Brodovsky, James Alexander. 2026. "Robust Inertial Navigation in GNSS-Denied Environments Using MEMS Grade Sensors and Passive Geophysical Aiding." PhD thesis, Philadelphia, PA: Temple University.
- Brodovsky, James, and Philip Dames. 2025. "MEMS-Nav: A MEMS-Grade Dataset for Navigation Research." Zenodo. <https://doi.org/10.5281/zenodo.17582434>.
- Brodovsky, James, and Philip Dames. 2026a. "Navigation in GNSS-Denied Environments Using MEMS-Grade Sensors and Geophysical Anomalies: A Particle Filter Approach." In *Proceedings of the ION 2026 Pacific PNT Meeting*, 399–410. Honolulu, Hawaii: Institute of Navigation. <https://doi.org/10.33012/2026.20618>.
- Brodovsky, James, and Philip Dames. 2026b. "Navigation in GNSS-Denied Environments Using MEMS-Grade Sensors and Geophysical Anomalies: A UKF Approach." In *Proceedings of the 2026 International Technical Meeting of the Institute of Navigation*, 155–64. Anaheim, California: Institute of Navigation. <https://doi.org/10.33012/2026.20508>.
- Burri, Michael, Janosch Nikolic, Pascal Gohl, Thomas Schneider, Joern Rehder, Sammy Omari, Markus W Achtelik, and Roland Siegwart. 2016. "The EuRoC Micro Aerial Vehicle Datasets." *The International Journal of Robotics Research* 35 (10): 1157–63.
- Canciani, Aaron, and John Raquet. 2016. "Absolute Positioning Using the Earth's Magnetic Anomaly Field." *NAVIGATION: Journal of the Institute of Navigation* 63 (2): 111–26.
- Canciani, Aaron, and John Raquet. 2017. "Airborne Magnetic Anomaly Navigation." *IEEE Transactions on Aerospace and Electronic Systems* 53 (1): 67–80.
- Carlevaris-Bianco, Nicholas, Arash K Ushani, and Ryan M Eustice. 2016. "University of Michigan North Campus Long-Term Vision and Lidar Dataset." *The International Journal of Robotics Research* 35 (9): 1023–35.
- Choi, Tsz Hei. 2025. "Sensor Logger." Mobile application for Android and iOS, <https://www.tszheichoi.com/sensorlogger>.
- Delmerico, Jeffrey, Titus Cieslewski, Henri Rebecq, Matthias Faessler, and Davide Scaramuzza. 2019. "Are We Ready for Autonomous Drone Racing? The UZH-FPV Drone Racing Dataset." In *2019 International Conference on Robotics and Automation (ICRA)*, 6713–19. IEEE.
- Fu, Guoyu Michael, Mohammed Khider, and Frank van Diggelen. 2020. "Android Raw GNSS Measurement Datasets for Precise Positioning." In *Proceedings of the 33rd International Technical Meeting of the Satellite Division of the Institute of Navigation (ION GNSS+ 2020)*, 1925–37. <https://doi.org/10.33012/2020.17628>.
- Geiger, Andreas, Philip Lenz, Christoph Stiller, and Raquel Urtasun. 2013. "Vision Meets Robotics: The KITTI Dataset." *The International Journal of Robotics Research* 32 (11): 1231–37.
- Groves, Paul D. 2013. *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems*. 2nd ed. Boston: Artech House.
- Herath, Sachini, Hang Yan, and Yasutaka Furukawa. 2020. "RoNIN: Robust Neural Inertial Navigation in the Wild: Benchmark, Evaluations, & New Methods." In *2020 IEEE International Conference on Robotics and Automation (ICRA)*, 3146–52. <https://doi.org/10.1109/ICRA40945.2020.9196860>.
- Huang, Albert S, Matthew Antone, Edwin Olson, Luke Fletcher, David Moore, Seth Teller, and John Leonard. 2010. "A High-Rate, Heterogeneous Data Set from the DARPA Urban Challenge." *The International Journal of Robotics Research* 29 (13): 1595–1601.
- Jeong, Jinyong, Younggun Cho, Young-Sik Shin, Hyunchul Roh, and Ayoung Kim. 2019. "Complex Urban Dataset with Multi-Level Sensors from Highly Diverse Urban Environments." *The International Journal of Robotics Research* 38 (6): 642–57.
- Lesur, Vincent, Mohamed Hamoudi, Yujin Choi, Jérôme Dyment, and Erwan Thébault. 2016. "Building the Second Version of the World Digital Magnetic Anomaly Map (WDMAM)." *Earth, Planets and Space* 68 (1): 27.
- Maddern, Will, Geoffrey Pascoe, Chris Linegar, and Paul Newman. 2017. "1 Year, 1000 Km: The Oxford RobotCar Dataset." *The International Journal of Robotics Research* 36 (1): 3–15.
- Miralles, Damian, Aurelie Bornot, Paul Rouquette, Nathan Levigne, Dennis M. Akos, Yu-Hsuan Chen, Sherman Lo, and Todd Walter. 2020. "An Assessment of GPS Spoofing Detection via Radio Power and Signal Quality Monitoring for Aviation Safety Operations." *IEEE Intelligent Transportation Systems Magazine* 12 (3): 136–46. <https://doi.org/10.1109/MITS.2020.2994117>.
- Nguyen, Thien-Minh, Shenghai Yuan, Muqing Cao, Yang Lyu, Thien H Nguyen, and Lihua Xie. 2022. "Ntu Viral: A Visual-Inertial-Ranging-Lidar Dataset, from an Aerial Vehicle Viewpoint." *The International Journal of Robotics Research* 41 (3): 270–80.
- NOAA NCEI Geomagnetic Modeling Team and British Geological Survey. 2024. "World Magnetic Model 2025." NOAA National Centers for Environmental Information. <https://doi.org/10.25921/aqfd-sd83>.
- Pandey, Gaurav, James R McBride, and Ryan M Eustice. 2011. "Ford Campus Vision and Lidar Data Set." *The International Journal of Robotics Research* 30 (13): 1543–52.
- Ramezani, Milad, Yiduo Wang, Marco Camurri, David Wisth, Matias Mattamala, and Maurice Fallon. 2020. "The Newer College Dataset: Handheld Lidar, Inertial and Vision with Ground Truth." In *2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 4353–60. IEEE.
- Sandwell, David T., Hugh Harper, Brook Tozer, and Walter H. F. Smith. 2021. "Gravity Field Recovery from Geodetic Altimeter Missions." *Advances in Space Research* 68 (2): 1059–72. <https://doi.org/10.1016/j.asr.2019.09.011>.
- Schubert, David, Thore Goll, Nikolaus Demmel, Vladyslav Usenko, Jörg Stückler, and Daniel Cremers. 2018. "The TUM VI Benchmark for Evaluating Visual-Inertial Odometry." In *2018 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 1680–87. IEEE.
- Shurin, Artur, Alex Saraev, Mor Yona, Yivgeni Gutnik, Sharon Faber, Aviad Etzion, and Itzik Klein. 2022. "The Autonomous Platforms Inertial Dataset." *IEEE Access*. <https://doi.org/10.1109/ACCESS.2022.3144076>.
- Tozer, Brook, David T. Sandwell, Walter H. F. Smith, Christopher Olson, James R. Beale, and Paul Wessel. 2019. "Global Bathymetry and Topography at 15 Arc Sec: SRTM15+." *Earth and Space Science* 6 (10): 1847–64. <https://doi.org/10.1029/2019EA000658>.
- Wang, Leyang, Qiwen Wu, Fei Wu, and Xiaoxing He. 2022. "Noise Content Assessment in GNSS Coordinate Time-Series with Autoregressive and Heteroscedastic Random Errors." *Geophysical Journal International* 231 (2): 856–76.
- Wessel, Paul, Joaquim F. Luis, Leonardo Uieda, Remko Scharroo, Florian Wobbe, Walter H. F. Smith, and Dongdong Tian. 2019. "The Generic Mapping Tools Version 6." *Geochemistry, Geophysics, Geosystems* 20 (11): 5556–64. <https://doi.org/10.1029/2019GC008515>.
- Wu, Lin, Hubiao Wang, Hua Chai, Lu Zhang, Houtse Hsu, and Yong Wang. 2017. "Performance Evaluation and Analysis for Gravity Matching Aided Navigation." *Sensors* 17 (4). <https://doi.org/10.3390/s17040769>.
- Yampolsky, Zeev, Yair Stolero, Nitsan Pri-Hadash, Dan Solodar, Shira Massas, Itai Savin, and Itzik Klein. 2024. "Multiple and Gyro-Free Inertial Datasets." *Scientific Data* 11 (1): 1080.
