# Basketball Shot Analyzer



A computer vision-based application that analyzes basketball shooting movements from video using MediaPipe Pose Landmarker, OpenCV, and Python.



## Features



- Upload basketball shooting videos.

- Detect body landmarks using MediaPipe Pose Landmarker.

- Analyze right-arm elbow angles.

- Calculate smoothed elbow angles and angular velocity.

- Identify movement phases throughout the shooting motion.

- Visualize results using interactive charts.

- Generate annotated videos.

- Export analysis data as CSV.

- Generate PDF analysis reports.



## Technology Stack



- Python

- Streamlit

- MediaPipe

- OpenCV

- NumPy

- Pandas

- Plotly

- Matplotlib

- ReportLab



## Installation



### 1. Clone the repository



```bash

git clone https://github.com/lakshsd476-afk/ShootingStarsAnalysis.git

cd ShootingStarsAnalysis

```



### 2. Create a virtual environment



```bash

python -m venv .venv

```



### 3. Activate the environment (Windows PowerShell)



```powershell

.\.venv\\Scripts\\Activate.ps1

```



### 4. Install dependencies



```bash

pip install -r requirements.txt

```



### 5. Run the application



```bash

streamlit run app.py

```



## MediaPipe Model



The application requires `pose_landmarker_full.task` in the project root directory.



## Usage



1. Launch the Streamlit application.

2. Upload a basketball shooting video.

3. Run the analysis.

4. Review movement metrics and interactive visualizations.

5. Preview and export the annotated video.

6. Download the CSV data and PDF report.



## Limitations



- Pose estimation depends on video quality, camera angle, lighting, and landmark visibility.

- Body landmarks are estimated and may not represent exact anatomical positions.

- Elbow-angle measurements can be affected by camera perspective and occlusion.

- Movement phases are algorithmic classifications, not expert coaching assessments.



## Author



Lakshya S Deshkulkarni



## Project Status



Developed as a computer vision and basketball movement analysis project.



## Application Screenshots

### Landing Page

![Landing Page](assets/screenshots/landing-page.png)

