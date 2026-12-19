package com.opencheps.vision;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;

import com.microsoft.onnxruntime.OnnxTensor;
import com.microsoft.onnxruntime.OrtEnvironment;
import com.microsoft.onnxruntime.OrtSession;
import com.microsoft.onnxruntime.OnnxValue;
import com.opencheps.util.Side;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;

public final class PieceClassifier {
    private static final String TAG = "OC/ChessTal";
    private static final int INPUT_SIDE = 64;
    private static final int CLASS_COUNT = 13;
    private static final float MIN_CONFIDENCE = 0.20f;

    // ChessTal order: bb, bk, bn, bp, bq, br, empty, wb, wk, wn, wp, wq, wr.
    private static final char[] CLASS_TO_PIECE = {
            'b', 'k', 'n', 'p', 'q', 'r', '.', 'B', 'K', 'N', 'P', 'Q', 'R'
    };

    private OrtEnvironment environment;
    private OrtSession session;
    private String inputName;
    private Side boardOrientation;
    private boolean ready;

    public PieceClassifier(Side orientation) {
        boardOrientation = orientation == null ? Side.WHITE : orientation;
    }

    public synchronized void initialize(Context context) throws Exception {
        if (ready) return;

        byte[] model;
        try (InputStream in = context.getAssets().open("models/chess_piece_classifier.onnx");
             ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[16384];
            int n;
            while ((n = in.read(buffer)) != -1) out.write(buffer, 0, n);
            model = out.toByteArray();
        }

        if (model.length < 1_000_000) {
            throw new IllegalStateException("ChessTal model missing or incomplete: " + model.length);
        }

        environment = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(2);
        session = environment.createSession(model, options);
        inputName = session.getInputNames().iterator().next();
        ready = true;
        Log.i(TAG, "ChessTal ONNX loaded (" + model.length + " bytes), input=" + inputName);
    }

    public synchronized boolean isTrained() {
        return ready;
    }

    public synchronized Side bootstrapSide() {
        return boardOrientation;
    }

    public synchronized void setBoardOrientation(Side side) {
        if (side != null) boardOrientation = side;
    }

    public synchronized char[][] classifyBoard(Bitmap screen, BoardDetector.Board board) {
        if (!ready || screen == null || board == null || board.square < 8f) return null;

        ByteBuffer bytes = ByteBuffer.allocateDirect(64 * INPUT_SIDE * INPUT_SIDE * 4)
                .order(ByteOrder.nativeOrder());
        FloatBuffer input = bytes.asFloatBuffer();
        int[] pixels = new int[INPUT_SIDE * INPUT_SIDE];

        // Screen coordinates are retained here. FenBuilder rotates the resulting grid
        // by 180 degrees when the user's selected side is Black.
        for (int row = 0; row < 8; row++) {
            for (int file = 0; file < 8; file++) {
                float squareLeft = board.left + file * board.square;
                float squareTop = board.top + row * board.square;
                int inset = Math.max(1, Math.round(board.square * 0.025f));
                int left = Math.max(0, Math.round(squareLeft) + inset);
                int top = Math.max(0, Math.round(squareTop) + inset);
                int right = Math.min(screen.getWidth(),
                        Math.round(squareLeft + board.square) - inset);
                int bottom = Math.min(screen.getHeight(),
                        Math.round(squareTop + board.square) - inset);
                if (right <= left || bottom <= top) return null;

                Bitmap tile = Bitmap.createBitmap(screen, left, top, right - left, bottom - top);
                Bitmap scaled = Bitmap.createScaledBitmap(tile, INPUT_SIDE, INPUT_SIDE, true);
                if (scaled != tile) tile.recycle();
                scaled.getPixels(pixels, 0, INPUT_SIDE, 0, 0, INPUT_SIDE, INPUT_SIDE);
                scaled.recycle();

                for (int pixel : pixels) {
                    int red = (pixel >> 16) & 255;
                    int green = (pixel >> 8) & 255;
                    int blue = pixel & 255;
                    input.put((red * 0.299f + green * 0.587f + blue * 0.114f) / 255f);
                }
            }
        }

        input.rewind();
        long[] shape = new long[]{64, 64, 64, 1};

        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, input, shape);
             OrtSession.Result result =
                     session.run(Collections.singletonMap(inputName, tensor))) {
            OnnxValue output = result.get(0);
            if (output == null) return null;
            Object raw = output.getValue();
            if (!(raw instanceof float[][])) {
                Log.e(TAG, "Unexpected ChessTal output type: " + raw.getClass().getName());
                return null;
            }

            float[][] probabilities = (float[][]) raw;
            if (probabilities.length != 64) return null;

            char[][] grid = new char[8][8];
            for (int square = 0; square < 64; square++) {
                float[] scores = probabilities[square];
                if (scores == null || scores.length < CLASS_COUNT) return null;

                int bestClass = 0;
                float bestScore = scores[0];
                for (int c = 1; c < CLASS_COUNT; c++) {
                    if (scores[c] > bestScore) {
                        bestScore = scores[c];
                        bestClass = c;
                    }
                }
                if (bestScore < MIN_CONFIDENCE) {
                    Log.d(TAG, "Low confidence on square " + square + ": " + bestScore);
                    return null;
                }
                grid[square / 8][square % 8] = CLASS_TO_PIECE[bestClass];
            }
            return grid;
        } catch (Exception e) {
            Log.e(TAG, "ChessTal inference failed", e);
            return null;
        }
    }

    public synchronized void reset() {
        // ONNX classifier is stateless; keep the loaded model in memory.
    }

    public synchronized void close() {
        ready = false;
        try { if (session != null) session.close(); } catch (Exception ignored) {}
        session = null;
        try { if (environment != null) environment.close(); } catch (Exception ignored) {}
        environment = null;
    }
}
