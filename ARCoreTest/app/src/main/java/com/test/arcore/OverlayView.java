package com.test.arcore;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.util.AttributeSet;
import android.view.View;

/**
 * Vue transparente superposee au flux AR.
 *
 * Mode DISTANCE (2 points) :
 *  - Cercle vert "1" / bleu "2"
 *  - Ligne pointillee blanche
 *  - Badge "47,3 cm"
 *
 * Mode SURFACE (N points, max 10) :
 *  - Cercles numerotes 1..N
 *  - Segments reliant les points dans l'ordre
 *  - Polygone rempli semi-transparent si ferme
 *  - Badge central affichant la surface calculee
 */
public class OverlayView extends View {

    // ── Pinceaux ─────────────────────────────────────────────────────────────
    private final Paint pointFill      = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint stableBorder   = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint stabilBorder   = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint segmentOutline  = new Paint(Paint.ANTI_ALIAS_FLAG); // contour noir
    private final Paint segmentLine     = new Paint(Paint.ANTI_ALIAS_FLAG); // trait blanc
    private final Paint closingOutline  = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint closingLine     = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint polygonFill    = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint indexText      = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint distText       = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint distBg         = new Paint(Paint.ANTI_ALIAS_FLAG);

    // Couleurs par index de point (tourne en boucle si > nb couleurs)
    private static final int[] POINT_COLORS = {
        0xFF43A047, // vert
        0xFF1E88E5, // bleu
        0xFFF4511E, // orange
        0xFF8E24AA, // violet
        0xFF00ACC1, // cyan
        0xFFE53935, // rouge
        0xFFFFB300, // ambre
        0xFF00897B, // teal
        0xFF6D4C41, // marron
        0xFF546E7A  // gris bleu
    };

    private volatile OverlayData data = new OverlayData();

    // ─────────────────────────────────────────────────────────────────────────
    //  OverlayData : immuable, produite chaque frame par MainActivity
    // ─────────────────────────────────────────────────────────────────────────

    public static final class OverlayData {
        /** Coordonnees ecran de chaque point du polygone. */
        public final float[] px;
        public final float[] py;
        /** Nombre de points valides dans px/py. */
        public final int     count;
        /** true = le polygone est ferme (N -> 1). */
        public final boolean isClosed;
        /** Texte de la distance (mode Distance) ou de la surface (mode Surface). */
        public final String  label;
        /** true = au moins un point est encore en stabilisation. */
        public final boolean anyStabilizing;

        /** Aucun point. */
        public OverlayData() {
            px = py = new float[0]; count = 0;
            isClosed = false; label = null; anyStabilizing = false;
        }

        public OverlayData(float[] px, float[] py, int count,
                           boolean isClosed, String label, boolean anyStabilizing) {
            this.px = px; this.py = py; this.count = count;
            this.isClosed = isClosed; this.label = label;
            this.anyStabilizing = anyStabilizing;
        }
    }

    public OverlayView(Context context)                     { super(context);        setup(); }
    public OverlayView(Context context, AttributeSet attrs) { super(context, attrs); setup(); }

    private float dp(float dp) { return dp * getResources().getDisplayMetrics().density; }

    private void setup() {
        pointFill.setStyle(Paint.Style.FILL);

        stableBorder.setColor(Color.WHITE);
        stableBorder.setStyle(Paint.Style.STROKE);
        stableBorder.setStrokeWidth(dp(3));

        stabilBorder.setColor(0xFFF57F00);
        stabilBorder.setStyle(Paint.Style.STROKE);
        stabilBorder.setStrokeWidth(dp(3));
        stabilBorder.setPathEffect(new DashPathEffect(new float[]{dp(8), dp(5)}, 0));

        // ── Segments principaux : contour noir + trait blanc par-dessus ────────
        // Technique "outlined stroke" : visible sur toute surface (blanc, noir, couleur)
        segmentOutline.setColor(0xFF000000);
        segmentOutline.setStyle(Paint.Style.STROKE);
        segmentOutline.setStrokeWidth(dp(8));
        segmentOutline.setPathEffect(new DashPathEffect(new float[]{dp(16), dp(8)}, 0));
        segmentOutline.setStrokeCap(Paint.Cap.ROUND);

        segmentLine.setColor(Color.WHITE);
        segmentLine.setStyle(Paint.Style.STROKE);
        segmentLine.setStrokeWidth(dp(3.5f));
        segmentLine.setPathEffect(new DashPathEffect(new float[]{dp(16), dp(8)}, 0));
        segmentLine.setStrokeCap(Paint.Cap.ROUND);

        // ── Segment de fermeture (jaune dore) : meme technique ───────────────
        closingOutline.setColor(0xFF000000);
        closingOutline.setStyle(Paint.Style.STROKE);
        closingOutline.setStrokeWidth(dp(7));
        closingOutline.setPathEffect(new DashPathEffect(new float[]{dp(10), dp(6)}, 0));
        closingOutline.setStrokeCap(Paint.Cap.ROUND);

        closingLine.setColor(0xFFFFD54F);
        closingLine.setStyle(Paint.Style.STROKE);
        closingLine.setStrokeWidth(dp(3f));
        closingLine.setPathEffect(new DashPathEffect(new float[]{dp(10), dp(6)}, 0));
        closingLine.setStrokeCap(Paint.Cap.ROUND);

        polygonFill.setColor(0x330D47A1); // bleu semi-transparent
        polygonFill.setStyle(Paint.Style.FILL);

        indexText.setColor(Color.WHITE);
        indexText.setTextSize(dp(15));
        indexText.setTextAlign(Paint.Align.CENTER);
        indexText.setTypeface(Typeface.DEFAULT_BOLD);

        distText.setColor(Color.WHITE);
        distText.setTextSize(dp(18));
        distText.setTextAlign(Paint.Align.CENTER);
        distText.setTypeface(Typeface.DEFAULT_BOLD);

        distBg.setColor(0xDD0D47A1);
        distBg.setStyle(Paint.Style.FILL);
    }

    public void update(OverlayData newData) {
        this.data = newData;
        postInvalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        final OverlayData d = data;
        if (d.count == 0) return;

        final float r = dp(22);

        // ── 1. Polygone rempli (si ferme et >= 3 points) ─────────────────────
        if (d.isClosed && d.count >= 3) {
            Path polyPath = new Path();
            polyPath.moveTo(d.px[0], d.py[0]);
            for (int i = 1; i < d.count; i++) polyPath.lineTo(d.px[i], d.py[i]);
            polyPath.close();
            canvas.drawPath(polyPath, polygonFill);
        }

        // ── 2. Segments entre les points (2 passes : contour noir + blanc) ─────
        for (int i = 0; i < d.count - 1; i++) {
            canvas.drawLine(d.px[i], d.py[i], d.px[i+1], d.py[i+1], segmentOutline);
            canvas.drawLine(d.px[i], d.py[i], d.px[i+1], d.py[i+1], segmentLine);
        }
        // Segment de fermeture (2 passes aussi)
        if (d.isClosed && d.count >= 2) {
            canvas.drawLine(d.px[d.count-1], d.py[d.count-1], d.px[0], d.py[0], closingOutline);
            canvas.drawLine(d.px[d.count-1], d.py[d.count-1], d.px[0], d.py[0], closingLine);
        }

        // ── 3. Badge label (distance ou surface) au centroide ────────────────
        if (d.label != null && d.count >= 2) {
            float cx = 0, cy = 0;
            for (int i = 0; i < d.count; i++) { cx += d.px[i]; cy += d.py[i]; }
            cx /= d.count; cy /= d.count;
            float pad = dp(12);
            float tw  = distText.measureText(d.label);
            float th  = distText.getTextSize();
            RectF bg  = new RectF(cx - tw/2f - pad, cy - th/2f - pad,
                                  cx + tw/2f + pad, cy + th/2f + pad);
            canvas.drawRoundRect(bg, dp(8), dp(8), distBg);
            canvas.drawText(d.label, cx, cy + th/3f, distText);
        }

        // ── 4. Cercles numerotes pour chaque point ───────────────────────────
        Paint border = d.anyStabilizing ? stabilBorder : stableBorder;
        for (int i = 0; i < d.count; i++) {
            int color = POINT_COLORS[i % POINT_COLORS.length];
            pointFill.setColor(color);
            pointFill.setAlpha(d.anyStabilizing ? 150 : 255);
            canvas.drawCircle(d.px[i], d.py[i], r, pointFill);
            canvas.drawCircle(d.px[i], d.py[i], r, border);
            canvas.drawText(String.valueOf(i + 1),
                    d.px[i], d.py[i] + indexText.getTextSize() / 3f, indexText);
        }
    }
}