package com.test.arcore;

import android.app.Activity;
import android.opengl.GLES20;
import android.opengl.GLSurfaceView;
import android.opengl.Matrix;
import android.os.Bundle;
import android.util.Log;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import com.google.ar.core.Anchor;
import com.google.ar.core.ArCoreApk;
import com.google.ar.core.Camera;
import com.google.ar.core.Config;
import com.google.ar.core.DepthPoint;
import com.google.ar.core.Frame;
import com.google.ar.core.HitResult;
import com.google.ar.core.InstantPlacementPoint;
import com.google.ar.core.Plane;

import com.google.ar.core.Pose;
import com.google.ar.core.Session;
import com.google.ar.core.Trackable;
import com.google.ar.core.TrackingFailureReason;
import com.google.ar.core.TrackingState;
import com.google.ar.core.exceptions.CameraNotAvailableException;
import com.google.ar.core.exceptions.UnavailableApkTooOldException;
import com.google.ar.core.exceptions.UnavailableArcoreNotInstalledException;
import com.google.ar.core.exceptions.UnavailableDeviceNotCompatibleException;
import com.google.ar.core.exceptions.UnavailableSdkTooOldException;
import com.google.ar.core.exceptions.UnavailableUserDeclinedInstallationException;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * App ARCore — Mesure de distance ET de surface avec :
 *  - Mode DISTANCE : 2 points → distance en cm
 *  - Mode SURFACE  : N points (max 10) → polygone + aire en cm² ou m²
 *  - Overlay AR (points numérotés, segments, polygone rempli, badge résultat)
 *  - Guidage utilisateur contextuel (machine à états)
 *  - Lissage des points (filtre moyenneur sur 10 frames)
 *  - Blocage si feature points insuffisants (surface trop unie)
 *  - Filtre distance : hits > 3,5 m rejetés
 */
public class MainActivity extends Activity implements GLSurfaceView.Renderer {

    private static final String TAG = "ARCoreTest";

    // ── Couleurs de la barre de guidage ───────────────────────────────────────
    private static final int COLOR_NEUTRAL     = 0xCC000000;
    private static final int COLOR_WARNING     = 0xCCE65100;
    private static final int COLOR_OK          = 0xCC1B5E20;
    private static final int COLOR_MEASURE     = 0xCC0D47A1;
    private static final int COLOR_STABILIZING = 0xCCE65100;

    /** Distance max acceptée (au-delà, erreur ML trop élevée). */
    private static final float MAX_HIT_DISTANCE_M = 3.5f;

    /** Nombre max de points en mode Surface. */
    private static final int MAX_SURFACE_POINTS = 10;

    // ── Mode de mesure ────────────────────────────────────────────────────────
    private enum MeasureMode { DISTANCE, SURFACE }
    private MeasureMode currentMode = MeasureMode.DISTANCE;

    // ── Vues ──────────────────────────────────────────────────────────────────
    private GLSurfaceView surfaceView;
    private TextView      statusText;
    private TextView      guidanceText;
    private OverlayView   overlayView;
    private Button        btnMode;

    // ── Session ARCore ────────────────────────────────────────────────────────
    private Session session;
    private boolean installRequested;
    private boolean depthEnabled = false;

    // ── Rendu ─────────────────────────────────────────────────────────────────
    private final BackgroundRenderer    backgroundRenderer    = new BackgroundRenderer();
    private final DisplayRotationHelper displayRotationHelper = new DisplayRotationHelper();

    // ── Viewport ─────────────────────────────────────────────────────────────
    private int viewportWidth  = 1;
    private int viewportHeight = 1;

    // ── Matrices MVP ──────────────────────────────────────────────────────────
    private final float[] viewMatrix = new float[16];
    private final float[] projMatrix = new float[16];

    // ── Gestion des taps ─────────────────────────────────────────────────────
    private final BlockingQueue<MotionEvent> tapQueue = new ArrayBlockingQueue<>(16);
    private GestureDetector gestureDetector;

    // ── Points de mesure ─────────────────────────────────────────────────────
    private final List<MeasurePoint> measurePoints = new ArrayList<>();

    // ── État : polygone fermé (mode Surface) ─────────────────────────────────
    private boolean polygonClosed = false;

    // ── Lissage des points (Filtre Moyenneur) ─────────────────────────────────
    private boolean   isSmoothing        = false;
    private float     tapX = 0f, tapY = 0f;
    private final List<Pose> smoothingPoses = new ArrayList<>();
    private Trackable smoothingTrackable = null;
    private int       smoothingFrameCount = 0;
    private static final int MAX_SMOOTHING_FRAMES = 10;

    // =========================================================================
    //  MeasurePoint : ancre ARCore + trackable source
    // =========================================================================

    private static final class MeasurePoint {
        final Anchor    anchor;
        final Trackable trackable;

        MeasurePoint(Anchor anchor, Trackable trackable) {
            this.anchor    = anchor;
            this.trackable = trackable;
        }

        /**
         * Retourne true si la pose est fiable :
         *  - Plan ARCore ou DepthPoint → toujours fiable
         *  - InstantPlacementPoint → fiable seulement si FULL_TRACKING
         */
        boolean isFullyTracked() {
            if (trackable instanceof InstantPlacementPoint) {
                return ((InstantPlacementPoint) trackable).getTrackingMethod()
                        == InstantPlacementPoint.TrackingMethod.FULL_TRACKING;
            }
            return true;
        }
    }

    // =========================================================================
    //  Cycle de vie Activity
    // =========================================================================

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        surfaceView  = findViewById(R.id.surfaceview);
        statusText   = findViewById(R.id.statusText);
        guidanceText = findViewById(R.id.guidanceText);
        overlayView  = findViewById(R.id.overlayView);
        btnMode      = findViewById(R.id.btnMode);

        // Bascule de mode au clic du bouton
        btnMode.setOnClickListener(v -> switchMode());

        // Long-press sur le GLSurfaceView → réinitialiser tous les points
        gestureDetector = new GestureDetector(this,
                new GestureDetector.SimpleOnGestureListener() {
                    @Override public boolean onSingleTapUp(MotionEvent e) {
                        tapQueue.offer(e); return true;
                    }
                    @Override public boolean onDown(MotionEvent e) { return true; }
                    @Override public void onLongPress(MotionEvent e) {
                        resetPoints();
                    }
                });

        surfaceView.setOnTouchListener((v, event) -> gestureDetector.onTouchEvent(event));
        surfaceView.setPreserveEGLContextOnPause(true);
        surfaceView.setEGLContextClientVersion(2);
        surfaceView.setEGLConfigChooser(8, 8, 8, 8, 16, 0);
        surfaceView.setRenderer(this);
        surfaceView.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        installRequested = false;
    }

    /** Réinitialise tous les points et l'état du polygone. */
    private void resetPoints() {
        for (MeasurePoint mp : measurePoints) mp.anchor.detach();
        measurePoints.clear();
        polygonClosed = false;
        isSmoothing   = false;
        runOnUiThread(() -> Toast.makeText(this, "Points réinitialisés", Toast.LENGTH_SHORT).show());
    }

    /** Bascule entre Mode Distance et Mode Surface. */
    private void switchMode() {
        resetPoints();
        if (currentMode == MeasureMode.DISTANCE) {
            currentMode = MeasureMode.SURFACE;
            runOnUiThread(() -> btnMode.setText("⬛ Surface"));
        } else {
            currentMode = MeasureMode.DISTANCE;
            runOnUiThread(() -> btnMode.setText("📐 Distance"));
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (session == null) {
            Exception exception = null;
            String message = null;
            try {
                switch (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
                    case INSTALL_REQUESTED: installRequested = true; return;
                    case INSTALLED: break;
                }
                if (!CameraPermissionHelper.hasCameraPermission(this)) {
                    CameraPermissionHelper.requestCameraPermission(this);
                    return;
                }
                session = new Session(this);
                Config config = new Config(session);
                config.setPlaneFindingMode(Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL);
                config.setUpdateMode(Config.UpdateMode.LATEST_CAMERA_IMAGE);
                config.setInstantPlacementMode(Config.InstantPlacementMode.LOCAL_Y_UP);
                if (session.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) {
                    config.setDepthMode(Config.DepthMode.AUTOMATIC);
                    depthEnabled = true;
                    Log.i(TAG, "Depth API activee");
                }
                session.configure(config);
            } catch (UnavailableArcoreNotInstalledException | UnavailableUserDeclinedInstallationException e) {
                message = "Installez Google Play Services for AR"; exception = e;
            } catch (UnavailableApkTooOldException e) {
                message = "Mettez a jour ARCore"; exception = e;
            } catch (UnavailableSdkTooOldException e) {
                message = "Mettez a jour cette application"; exception = e;
            } catch (UnavailableDeviceNotCompatibleException e) {
                message = "Appareil non compatible ARCore"; exception = e;
            } catch (Exception e) {
                message = "Erreur de session ARCore"; exception = e;
            }
            if (message != null) {
                Toast.makeText(this, message, Toast.LENGTH_LONG).show();
                Log.e(TAG, message, exception);
                return;
            }
        }
        try {
            session.resume();
        } catch (CameraNotAvailableException e) {
            Toast.makeText(this, "Camera non disponible", Toast.LENGTH_LONG).show();
            session = null;
            return;
        }
        surfaceView.onResume();
        displayRotationHelper.onResume(this);
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (session != null) {
            displayRotationHelper.onPause();
            surfaceView.onPause();
            session.pause();
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(requestCode, permissions, results);
        if (!CameraPermissionHelper.hasCameraPermission(this)) {
            Toast.makeText(this, "Permission camera requise", Toast.LENGTH_LONG).show();
            if (!CameraPermissionHelper.shouldShowRequestPermissionRationale(this))
                CameraPermissionHelper.launchPermissionSettings(this);
            finish();
        }
    }

    // =========================================================================
    //  GLSurfaceView.Renderer
    // =========================================================================

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        GLES20.glClearColor(0f, 0f, 0f, 1f);
        try { backgroundRenderer.createOnGlThread(this); }
        catch (Exception e) { Log.e(TAG, "Erreur init OpenGL", e); }
    }

    @Override
    public void onSurfaceChanged(GL10 gl, int width, int height) {
        displayRotationHelper.onSurfaceChanged(width, height);
        GLES20.glViewport(0, 0, width, height);
        viewportWidth  = width;
        viewportHeight = height;
    }

    @Override
    public void onDrawFrame(GL10 gl) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT | GLES20.GL_DEPTH_BUFFER_BIT);
        if (session == null) return;
        displayRotationHelper.updateSessionIfNeeded(session);
        try {
            session.setCameraTextureName(backgroundRenderer.getTextureId());
            Frame  frame  = session.update();
            Camera camera = frame.getCamera();

            backgroundRenderer.draw(frame);

            handleTap(frame, camera);

            int planeCount = 0;
            for (Plane p : session.getAllTrackables(Plane.class))
                if (p.getTrackingState() == TrackingState.TRACKING) planeCount++;

            updateOverlay(camera);
            updateStatusBar(camera, planeCount);
            updateGuidanceBar(camera, planeCount);
        } catch (Throwable t) {
            Log.e(TAG, "Erreur rendu AR", t);
        }
    }

    // =========================================================================
    //  Tap et placement d'ancres (avec lissage)
    // =========================================================================

    private void handleTap(Frame frame, Camera camera) {
        MotionEvent tap = tapQueue.poll();

        // En mode Surface, si le polygone est déjà fermé, un tap réinitialise
        if (tap != null && polygonClosed) {
            resetPoints();
            return;
        }

        if (tap != null && camera.getTrackingState() == TrackingState.TRACKING) {
            if (!isSmoothing) {
                tapX = tap.getX();
                tapY = tap.getY();
                isSmoothing = true;
                smoothingPoses.clear();
                smoothingTrackable = null;
                smoothingFrameCount = 0;
            }
        }

        if (isSmoothing) {
            smoothingFrameCount++;

            for (HitResult hit : frame.hitTest(tapX, tapY)) {
                if (hit.getDistance() > MAX_HIT_DISTANCE_M) continue;

                Trackable trackable = hit.getTrackable();
                boolean isPlaneHit   = trackable instanceof Plane
                        && ((Plane) trackable).isPoseInPolygon(hit.getHitPose());
                boolean isDepthHit   = trackable instanceof DepthPoint;
                boolean isInstantHit = trackable instanceof InstantPlacementPoint;

                if (isPlaneHit || isDepthHit || isInstantHit) {
                    smoothingPoses.add(hit.getHitPose());
                    smoothingTrackable = trackable;
                    break;
                }
            }

            if (smoothingFrameCount >= MAX_SMOOTHING_FRAMES) {
                if (!smoothingPoses.isEmpty() && smoothingTrackable != null) {
                    // Calcul de la pose moyenne
                    float avgTx = 0, avgTy = 0, avgTz = 0;
                    for (Pose p : smoothingPoses) {
                        avgTx += p.tx(); avgTy += p.ty(); avgTz += p.tz();
                    }
                    int count = smoothingPoses.size();
                    avgTx /= count; avgTy /= count; avgTz /= count;
                    Pose last = smoothingPoses.get(count - 1);
                    Pose averagedPose = new Pose(
                            new float[]{avgTx, avgTy, avgTz},
                            last.getRotationQuaternion()
                    );
                    commitPoint(averagedPose, smoothingTrackable);
                }
                isSmoothing = false;
            }
        }
    }

    /**
     * Ajoute un point validé (lissé) à la liste selon le mode courant.
     */
    private void commitPoint(Pose pose, Trackable trackable) {
        if (currentMode == MeasureMode.DISTANCE) {
            // Mode Distance : max 2 points, réinitialisation au 3ème
            if (measurePoints.size() >= 2) {
                for (MeasurePoint mp : measurePoints) mp.anchor.detach();
                measurePoints.clear();
            }
            measurePoints.add(new MeasurePoint(trackable.createAnchor(pose), trackable));

        } else {
            // Mode Surface : max MAX_SURFACE_POINTS, puis fermeture auto
            if (polygonClosed) return;
            if (measurePoints.size() >= MAX_SURFACE_POINTS) {
                polygonClosed = true;
                return;
            }
            measurePoints.add(new MeasurePoint(trackable.createAnchor(pose), trackable));
            // Fermeture automatique si l'utilisateur retape sur le 1er point
            // (proximité < 15 cm en 2D écran)
            if (measurePoints.size() >= 3) {
                MeasurePoint first = measurePoints.get(0);
                MeasurePoint last  = measurePoints.get(measurePoints.size() - 1);
                float dist3D = computeDistance3D(first.anchor, last.anchor);
                if (dist3D < 0.15f) { // 15 cm en 3D → on ferme
                    measurePoints.remove(measurePoints.size() - 1);
                    last.anchor.detach();
                    polygonClosed = true;
                }
            }
        }
    }

    // =========================================================================
    //  Projection 3D → coordonnées écran
    // =========================================================================

    private float[] projectToScreen(Anchor anchor, float[] viewMat, float[] projMat) {
        if (anchor.getTrackingState() == TrackingState.STOPPED) return null;
        float[] t = anchor.getPose().getTranslation();
        float[] world = {t[0], t[1], t[2], 1f};
        float[] view  = new float[4];
        Matrix.multiplyMV(view, 0, viewMat, 0, world, 0);
        if (view[2] > 0f) return null;
        float[] clip = new float[4];
        Matrix.multiplyMV(clip, 0, projMat, 0, view, 0);
        float w = clip[3];
        if (Math.abs(w) < 1e-5f) return null;
        float ndcX = clip[0] / w;
        float ndcY = clip[1] / w;
        if (ndcX < -1f || ndcX > 1f || ndcY < -1f || ndcY > 1f) return null;
        return new float[]{
                (ndcX + 1f) * 0.5f * viewportWidth,
                (1f  - ndcY) * 0.5f * viewportHeight
        };
    }

    // =========================================================================
    //  Calculs métriques
    // =========================================================================

    /** Distance euclidienne 3D entre deux ancres (en mètres). */
    private float computeDistance3D(Anchor a1, Anchor a2) {
        Pose p1 = a1.getPose(), p2 = a2.getPose();
        float dx = p1.tx()-p2.tx(), dy = p1.ty()-p2.ty(), dz = p1.tz()-p2.tz();
        return (float) Math.sqrt(dx*dx + dy*dy + dz*dz);
    }

    /** Distance en centimètres entre deux ancres. */
    private float computeDistanceCm(Anchor a1, Anchor a2) {
        return computeDistance3D(a1, a2) * 100f;
    }

    /**
     * Aire du polygone 3D (en cm²) via la formule du produit vectoriel de Shoelace.
     * Robuste pour tout plan 3D (mur, sol, plafond incliné).
     *
     * Principe : A = 0.5 * |Σ (Pi × Pi+1)|
     */
    private float computeAreaCm2(List<MeasurePoint> pts) {
        int n = pts.size();
        if (n < 3) return 0f;

        float sumX = 0, sumY = 0, sumZ = 0;
        for (int i = 0; i < n; i++) {
            Pose pi = pts.get(i).anchor.getPose();
            Pose pj = pts.get((i + 1) % n).anchor.getPose();
            // Produit croisé Pi × Pj
            sumX += pi.ty() * pj.tz() - pi.tz() * pj.ty();
            sumY += pi.tz() * pj.tx() - pi.tx() * pj.tz();
            sumZ += pi.tx() * pj.ty() - pi.ty() * pj.tx();
        }
        // Magnitude du vecteur résultant × 0.5 → aire en m²
        double areaMeter2 = 0.5 * Math.sqrt(sumX*sumX + sumY*sumY + sumZ*sumZ);
        return (float)(areaMeter2 * 10000.0); // → cm²
    }

    // =========================================================================
    //  Mise à jour de l'overlay
    // =========================================================================

    private void updateOverlay(Camera camera) {
        camera.getViewMatrix(viewMatrix, 0);
        camera.getProjectionMatrix(projMatrix, 0, 0.1f, 100f);

        int n = measurePoints.size();
        if (n == 0) {
            overlayView.update(new OverlayView.OverlayData());
            return;
        }

        float[] pxArr = new float[n];
        float[] pyArr = new float[n];
        int     validCount = 0;
        boolean anyStab = false;

        for (int i = 0; i < n; i++) {
            float[] proj = projectToScreen(measurePoints.get(i).anchor, viewMatrix, projMatrix);
            if (proj != null) {
                pxArr[i] = proj[0];
                pyArr[i] = proj[1];
                validCount++;
            } else {
                pxArr[i] = -1f;
                pyArr[i] = -1f;
            }
            if (!measurePoints.get(i).isFullyTracked()) anyStab = true;
        }

        String label = null;
        if (currentMode == MeasureMode.DISTANCE && n >= 2) {
            float cm = computeDistanceCm(measurePoints.get(0).anchor, measurePoints.get(1).anchor);
            String prefix = anyStab ? "~" : "";
            label = prefix + String.format(Locale.FRANCE, "%.1f cm", cm);

        } else if (currentMode == MeasureMode.SURFACE && (n >= 3 && polygonClosed)) {
            float cm2 = computeAreaCm2(measurePoints);
            if (cm2 >= 10000f) {
                // Afficher en m² si >= 1 m²
                label = String.format(Locale.FRANCE, "%.2f m²", cm2 / 10000f);
            } else {
                label = String.format(Locale.FRANCE, "%.0f cm²", cm2);
            }
        }

        overlayView.update(new OverlayView.OverlayData(
                pxArr, pyArr, n, polygonClosed, label, anyStab));
    }

    // =========================================================================
    //  Barre technique (haut)
    // =========================================================================

    private void updateStatusBar(Camera camera, int planeCount) {
        String state = camera.getTrackingState() == TrackingState.TRACKING ? "OK"
                     : camera.getTrackingState().name();
        String modeStr = currentMode == MeasureMode.DISTANCE ? "DIST" : "SURF";
        String text = "Mode:" + modeStr
                + "  Tracking:" + state
                + "  Plans:" + planeCount
                + "  Depth:" + (depthEnabled ? "ON" : "OFF")
                + "  Pts:" + measurePoints.size()
                + (currentMode == MeasureMode.SURFACE ? "/" + MAX_SURFACE_POINTS : "/2");
        runOnUiThread(() -> statusText.setText(text));
    }

    // =========================================================================
    //  Barre de guidage (bas) — machine à états
    // =========================================================================

    private void updateGuidanceBar(Camera camera, int planeCount) {
        TrackingState state = camera.getTrackingState();
        String message;
        int bgColor;

        // ── Erreurs de tracking ──
        if (state == TrackingState.PAUSED || state == TrackingState.STOPPED) {
            bgColor = COLOR_WARNING;
            TrackingFailureReason reason = camera.getTrackingFailureReason();
            switch (reason) {
                case INSUFFICIENT_LIGHT:
                    message = "Eclairage insuffisant\nAllumez la lumiere ou approchez d une fenetre";
                    break;
                case EXCESSIVE_MOTION:
                    message = "Mouvement trop rapide\nBougez la camera plus lentement";
                    break;
                case INSUFFICIENT_FEATURES:
                    message = "Surface trop uniforme\nPointez vers une zone plus texturee";
                    break;
                case CAMERA_UNAVAILABLE:
                    message = "Camera indisponible\nVerifiez qu aucune autre app ne l utilise";
                    break;
                case BAD_STATE:
                    message = "Erreur interne ARCore\nFermez et relancez l application";
                    break;
                default:
                    message = "Initialisation en cours\nBougez doucement vers le sol";
                    bgColor = COLOR_NEUTRAL;
                    break;
            }

        // ── Lissage en cours ──
        } else if (isSmoothing) {
            message = "Lissage en cours...\nMaintenez la camera stable";
            bgColor = COLOR_STABILIZING;

        // ── MODE DISTANCE ──
        } else if (currentMode == MeasureMode.DISTANCE) {
            boolean stab1 = measurePoints.size() >= 1 && !measurePoints.get(0).isFullyTracked();
            boolean stab2 = measurePoints.size() >= 2 && !measurePoints.get(1).isFullyTracked();

            if (measurePoints.size() == 2) {
                if (stab1 || stab2) {
                    message = "Stabilisation en cours...\nNe bougez plus le telephone";
                    bgColor = COLOR_STABILIZING;
                } else {
                    message = "Mesure precise affichee\nTapez pour recommencer";
                    bgColor = COLOR_MEASURE;
                }
            } else if (measurePoints.size() == 1) {
                if (stab1) {
                    message = "Point 1 en stabilisation...\nNe bougez plus le telephone";
                    bgColor = COLOR_STABILIZING;
                } else {
                    message = "Point 1 stable\nTapez un 2e point pour mesurer";
                    bgColor = COLOR_OK;
                }
            } else if (planeCount > 0) {
                message = "Mode DISTANCE\nTapez sur une surface pour le point 1";
                bgColor = COLOR_OK;
            } else {
                message = "Bougez lentement vers le sol\nRestez a moins de 3,5 m de la surface";
                bgColor = COLOR_NEUTRAL;
            }

        // ── MODE SURFACE ──
        } else {
            int n = measurePoints.size();
            if (polygonClosed) {
                message = "Surface calculee !\nAppuyez pour recommencer  |  Maintenez pour reinitialiser";
                bgColor = COLOR_MEASURE;
            } else if (n >= MAX_SURFACE_POINTS) {
                // Fermeture automatique au prochain point
                message = "Limite de " + MAX_SURFACE_POINTS + " points atteinte\nPolygone ferme automatiquement";
                bgColor = COLOR_MEASURE;
            } else if (n == 0) {
                message = "Mode SURFACE\nTapez pour placer le point 1 du polygone";
                bgColor = planeCount > 0 ? COLOR_OK : COLOR_NEUTRAL;
            } else if (n < 3) {
                message = "Point " + n + " place\nTapez pour ajouter le point " + (n+1) + " (" + n + "/3 min)";
                bgColor = COLOR_OK;
            } else {
                message = n + " points places\nTapez pour continuer  |  Tapez pres du point 1 pour fermer";
                bgColor = COLOR_OK;
            }
        }

        final String m = message;
        final int    c = bgColor;
        runOnUiThread(() -> { guidanceText.setText(m); guidanceText.setBackgroundColor(c); });
    }
}