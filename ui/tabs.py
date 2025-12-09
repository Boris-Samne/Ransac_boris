# UI tabs module
# ui/tabs.py
import os
import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
import open3d as o3d

from processing.las_loader import load_las_laz
from processing.ransac_plane import detect_planes
from processing.ransac_line import detect_lines_2d, line_segment_from_inliers_2d
from processing.hull import convex_hull_2d
from utils.colors import generate_distinct_colors

# Worker threads
class WorkerBase(QtCore.QThread):
    finished_signal = QtCore.pyqtSignal(object)  # emit result
    progress_signal = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()

class PlaneWorker(WorkerBase):
    def __init__(self, points, params):
        super().__init__()
        self.points = points
        self.params = params

    def run(self):
        self.progress_signal.emit("Start plane detection")
        try:
            planes = detect_planes(self.points,
                                   threshold=self.params.get('threshold',0.02),
                                   min_inliers=self.params.get('min_inliers',500),
                                   max_iterations=self.params.get('max_iter',800),
                                   max_planes=self.params.get('max_planes',5),
                                   use_open3d=True)
            self.finished_signal.emit(planes)
        except Exception as e:
            self.finished_signal.emit({'error':str(e)})

class LineWorker(WorkerBase):
    def __init__(self, points, plane_dicts, params):
        super().__init__()
        self.points = points
        self.plane_dicts = plane_dicts
        self.params = params

    def run(self):
        try:
            results = []
            for p in self.plane_dicts:
                indices = p['indices']
                pts3 = self.points[indices]
                # project to plane coords
                plane = p['plane']
                a,b,c,d = plane
                normal = np.array([a,b,c])
                # projection
                distances = (pts3 @ normal) + d
                proj3d = pts3 - np.outer(distances, normal)
                origin = proj3d.mean(axis=0)
                # basis u,v
                if abs(normal[0]) < 0.9:
                    a_vec = np.array([1.0,0.0,0.0])
                else:
                    a_vec = np.array([0.0,1.0,0.0])
                u = np.cross(normal, a_vec); u /= np.linalg.norm(u)
                v = np.cross(normal, u); v /= np.linalg.norm(v)
                coords2d = np.column_stack(((proj3d-origin) @ u, (proj3d-origin) @ v))
                # detect lines
                lines2d = detect_lines_2d(coords2d,
                                         threshold=self.params.get('line_threshold',0.05),
                                         min_inliers=self.params.get('line_min_inliers',30),
                                         max_iterations=self.params.get('line_max_iter',500),
                                         max_lines=self.params.get('max_lines',10))
                # convert to 3D segments
                lines3d = []
                for ln in lines2d:
                    local_idx = ln['indices']
                    pts_in = coords2d[local_idx]
                    p0, dvec = ln['p0'], ln['d']
                    s2d, e2d = line_segment_from_inliers_2d(pts_in, p0, dvec)
                    s3d = origin + s2d[0]*u + s2d[1]*v
                    e3d = origin + e2d[0]*u + e2d[1]*v
                    lines3d.append({'start': s3d, 'end': e3d, 'count': ln['count']})
                results.append({'plane': p['plane'], 'indices': p['indices'], 'lines3d': lines3d})
            self.finished_signal.emit(results)
        except Exception as e:
            self.finished_signal.emit({'error':str(e)})

class HullWorker(WorkerBase):
    def __init__(self, points, plane_dicts):
        super().__init__()
        self.points = points
        self.plane_dicts = plane_dicts
    def run(self):
        try:
            results = []
            for p in self.plane_dicts:
                indices = p['indices']
                pts3 = self.points[indices]
                a,b,c,d = p['plane']
                normal = np.array([a,b,c])
                distances = (pts3 @ normal) + d
                proj3d = pts3 - np.outer(distances, normal)
                origin = proj3d.mean(axis=0)
                if abs(normal[0]) < 0.9:
                    a_vec = np.array([1.0,0.0,0.0])
                else:
                    a_vec = np.array([0.0,1.0,0.0])
                u = np.cross(normal, a_vec); u /= np.linalg.norm(u)
                v = np.cross(normal, u); v /= np.linalg.norm(v)
                coords2d = np.column_stack(((proj3d-origin) @ u, (proj3d-origin) @ v))
                hull2d = convex_hull_2d(coords2d)
                hull3d = np.array([origin + p[0]*u + p[1]*v for p in hull2d])
                results.append({'plane': p['plane'], 'indices': p['indices'], 'hull3d': hull3d})
            self.finished_signal.emit(results)
        except Exception as e:
            self.finished_signal.emit({'error':str(e)})


# Main tabs UI
class MainTabs(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RANSAC - Plans / Droites / Contours")
        self.resize(1100, 600)

        # central widget
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        # Shared data
        self.points_np = None
        self.planes = []  # list of dicts with keys: plane, indices, count, maybe hull3d/lines3d

        # top: file load + info
        top_row = QtWidgets.QHBoxLayout()
        self.load_btn = QtWidgets.QPushButton("Charger nuage")
        self.load_btn.clicked.connect(self.open_file)
        top_row.addWidget(self.load_btn)
        self.info_label = QtWidgets.QLabel("Aucun fichier chargé.")
        top_row.addWidget(self.info_label)
        top_row.addStretch()
        layout.addLayout(top_row)

        # Tab widget
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        # Tab 1 - Plans
        self.tab_planes = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_planes, "Plans")
        self._init_tab_plans()

        # Tab 2 - Lines
        self.tab_lines = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_lines, "Droites")
        self._init_tab_lines()

        # Tab 3 - Contours
        self.tab_hull = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_hull, "Contours")
        self._init_tab_hull()

    # -------------------------
    # File loading
    # -------------------------
    def open_file(self):
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open cloud", "", "Point Clouds (*.ply *.pcd *.xyz *.txt *.las *.laz)")
        if not fname:
            return
        try:
            ext = os.path.splitext(fname)[1].lower()
            if ext in ['.las', '.laz']:
                pts = load_las_laz(fname)
            elif ext in ['.xyz', '.txt']:
                arr = np.loadtxt(fname)
                if arr.ndim == 1 and arr.size>=3:
                    arr = arr.reshape(1,-1)
                if arr.shape[1] > 3:
                    pts = arr[:, -3:]
                else:
                    pts = arr[:, :3]
            else:
                pcd = o3d.io.read_point_cloud(fname)
                if pcd.is_empty():
                    raise Exception("Impossible de lire le fichier.")
                pts = np.asarray(pcd.points)
            if pts is None or pts.shape[0]==0:
                raise Exception("Aucun point trouvé.")
            self.points_np = pts.astype(float)
            self.info_label.setText(f"Chargé: {os.path.basename(fname)} ({self.points_np.shape[0]} pts)")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Erreur", f"Erreur chargement: {e}")

    # -------------------------
    # Tab Plans UI & actions
    # -------------------------
    def _init_tab_plans(self):
        layout = QtWidgets.QVBoxLayout(self.tab_planes)
        form = QtWidgets.QFormLayout()
        self.plan_threshold = QtWidgets.QLineEdit("0.02")
        self.plan_min = QtWidgets.QLineEdit("800")
        self.plan_iter = QtWidgets.QLineEdit("800")
        self.plan_max = QtWidgets.QLineEdit("5")
        form.addRow("Seuil plan (m):", self.plan_threshold)
        form.addRow("Min inliers:", self.plan_min)
        form.addRow("Max iterations:", self.plan_iter)
        form.addRow("Max plans:", self.plan_max)
        layout.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_detect_planes = QtWidgets.QPushButton("Détecter plans")
        self.btn_detect_planes.clicked.connect(self.on_detect_planes)
        self.btn_visualize_planes = QtWidgets.QPushButton("Visualiser plans")
        self.btn_visualize_planes.clicked.connect(self.visualize_planes)
        btn_row.addWidget(self.btn_detect_planes)
        btn_row.addWidget(self.btn_visualize_planes)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.plane_log = QtWidgets.QTextEdit()
        self.plane_log.setReadOnly(True)
        layout.addWidget(self.plane_log)

    def on_detect_planes(self):
        if self.points_np is None:
            QtWidgets.QMessageBox.warning(self, "Info", "Charge d'abord un nuage.")
            return
        try:
            params = {
                'threshold': float(self.plan_threshold.text()),
                'min_inliers': int(self.plan_min.text()),
                'max_iter': int(self.plan_iter.text()),
                'max_planes': int(self.plan_max.text())
            }
        except Exception:
            QtWidgets.QMessageBox.warning(self, "Param", "Vérifie les paramètres.")
            return
        self.plane_log.append("Démarrage détection plans...")
        self.btn_detect_planes.setEnabled(False)
        self.plane_worker = PlaneWorker(self.points_np, params)
        self.plane_worker.progress_signal.connect(self.plane_log.append)
        self.plane_worker.finished_signal.connect(self.on_planes_finished)
        self.plane_worker.start()

    def on_planes_finished(self, result):
        self.btn_detect_planes.setEnabled(True)
        if isinstance(result, dict) and result.get('error'):
            self.plane_log.append("Erreur: " + result['error'])
            return
        self.planes = result
        self.plane_log.append(f"{len(self.planes)} plans détectés.")
        for i,p in enumerate(self.planes):
            self.plane_log.append(f"Plan {i+1}: {p['count']} pts")
        # keep current tab visible

    def visualize_planes(self):
        if self.points_np is None:
            QtWidgets.QMessageBox.warning(self, "Info", "Charge d'abord un nuage.")
            return
        colors = np.tile(np.array([0.75,0.75,0.75]), (self.points_np.shape[0],1))
        cmap = generate_distinct_colors(len(self.planes))
        for i,p in enumerate(self.planes):
            colors[p['indices']] = cmap[i % len(cmap)]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points_np)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.visualization.draw_geometries([pcd], window_name="Detected Planes")

    # -------------------------
    # Tab Lines UI & actions
    # -------------------------
    def _init_tab_lines(self):
        layout = QtWidgets.QVBoxLayout(self.tab_lines)
        form = QtWidgets.QFormLayout()
        self.line_threshold = QtWidgets.QLineEdit("0.05")
        self.line_min = QtWidgets.QLineEdit("50")
        self.line_iter = QtWidgets.QLineEdit("500")
        self.line_max = QtWidgets.QLineEdit("6")
        form.addRow("Seuil ligne (m):", self.line_threshold)
        form.addRow("Min inliers ligne:", self.line_min)
        form.addRow("Max iterations ligne:", self.line_iter)
        form.addRow("Max lines par plan:", self.line_max)
        layout.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_detect_lines = QtWidgets.QPushButton("Détecter droites (sur plans détectés)")
        self.btn_detect_lines.clicked.connect(self.on_detect_lines)
        self.btn_visualize_lines = QtWidgets.QPushButton("Visualiser droites")
        self.btn_visualize_lines.clicked.connect(self.visualize_lines)
        btn_row.addWidget(self.btn_detect_lines)
        btn_row.addWidget(self.btn_visualize_lines)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.lines_log = QtWidgets.QTextEdit()
        self.lines_log.setReadOnly(True)
        layout.addWidget(self.lines_log)

    def on_detect_lines(self):
        if not self.planes:
            QtWidgets.QMessageBox.warning(self, "Info", "Aucun plan détecté. Lance d'abord la détection de plans.")
            return
        try:
            params = {
                'line_threshold': float(self.line_threshold.text()),
                'line_min_inliers': int(self.line_min.text()),
                'line_max_iter': int(self.line_iter.text()),
                'max_lines': int(self.line_max.text())
            }
        except Exception:
            QtWidgets.QMessageBox.warning(self, "Param", "Vérifie les paramètres.")
            return
        self.lines_log.append("Démarrage détection droites...")
        self.btn_detect_lines.setEnabled(False)
        self.line_worker = LineWorker(self.points_np, self.planes, params)
        self.line_worker.finished_signal.connect(self.on_lines_finished)
        self.line_worker.start()

    def on_lines_finished(self, result):
        self.btn_detect_lines.setEnabled(True)
        if isinstance(result, dict) and result.get('error'):
            self.lines_log.append("Erreur: " + result['error'])
            return
        # integrate lines into planes
        for i, res in enumerate(result):
            self.planes[i].setdefault('lines3d', res.get('lines3d', []))
            self.lines_log.append(f"Plan {i+1}: {len(res.get('lines3d', []))} droites")
        self.lines_log.append("Détection droites terminée.")

    def visualize_lines(self):
        if self.points_np is None:
            QtWidgets.QMessageBox.warning(self, "Info", "Charge d'abord un nuage.")
            return
        geometries = []
        # base cloud colored by plane or gray
        colors = np.tile(np.array([0.75,0.75,0.75]), (self.points_np.shape[0],1))
        cmap = generate_distinct_colors(len(self.planes))
        for i,p in enumerate(self.planes):
            colors[p['indices']] = cmap[i % len(cmap)]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points_np)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        geometries.append(pcd)
        # add lines as LineSets
        for p in self.planes:
            for ln in p.get('lines3d', []):
                seg = np.vstack((ln['start'], ln['end']))
                ls = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(seg),
                                          lines=o3d.utility.Vector2iVector([[0,1]]))
                ls.colors = o3d.utility.Vector3dVector([[1.0, 1.0, 0.0]])
                geometries.append(ls)
        o3d.visualization.draw_geometries(geometries, window_name="Detected Lines")

    # -------------------------
    # Tab Hull UI & actions
    # -------------------------
    def _init_tab_hull(self):
        layout = QtWidgets.QVBoxLayout(self.tab_hull)
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_detect_hull = QtWidgets.QPushButton("Détecter contours")
        self.btn_detect_hull.clicked.connect(self.on_detect_hull)
        self.btn_visualize_hull = QtWidgets.QPushButton("Visualiser contours")
        self.btn_visualize_hull.clicked.connect(self.visualize_hull)
        btn_row.addWidget(self.btn_detect_hull)
        btn_row.addWidget(self.btn_visualize_hull)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        self.hull_log = QtWidgets.QTextEdit()
        self.hull_log.setReadOnly(True)
        layout.addWidget(self.hull_log)

    def on_detect_hull(self):
        if not self.planes:
            QtWidgets.QMessageBox.warning(self, "Info", "Aucun plan détecté.")
            return
        self.hull_log.append("Démarrage détection contours...")
        self.btn_detect_hull.setEnabled(False)
        self.hull_worker = HullWorker(self.points_np, self.planes)
        self.hull_worker.finished_signal.connect(self.on_hull_finished)
        self.hull_worker.start()

    def on_hull_finished(self, result):
        self.btn_detect_hull.setEnabled(True)
        if isinstance(result, dict) and result.get('error'):
            self.hull_log.append("Erreur: " + result['error'])
            return
        # integrate hulls into planes
        for i,res in enumerate(result):
            self.planes[i]['hull3d'] = res.get('hull3d', np.array([]))
            self.hull_log.append(f"Plan {i+1}: hull pts = {len(self.planes[i]['hull3d'])}")
        self.hull_log.append("Contours détectés.")

    def visualize_hull(self):
        if self.points_np is None:
            QtWidgets.QMessageBox.warning(self, "Info", "Charge d'abord un nuage.")
            return
        geometries = []
        colors = np.tile(np.array([0.75,0.75,0.75]), (self.points_np.shape[0],1))
        cmap = generate_distinct_colors(len(self.planes))
        for i,p in enumerate(self.planes):
            colors[p['indices']] = cmap[i % len(cmap)]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points_np)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        geometries.append(pcd)
        # add hulls as LineSets
        for p in self.planes:
            hull = p.get('hull3d', None)
            if hull is None or hull.shape[0] < 2:
                continue
            pts = hull
            lines = [[i, (i+1)%len(pts)] for i in range(len(pts))]
            line_set = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(pts),
                                            lines=o3d.utility.Vector2iVector(lines))
            line_set.colors = o3d.utility.Vector3dVector([[1.0, 0.0, 0.0] for _ in lines])
            geometries.append(line_set)
        o3d.visualization.draw_geometries(geometries, window_name="Contours (Hulls)")

