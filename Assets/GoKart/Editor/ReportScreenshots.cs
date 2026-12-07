using System;
using System.IO;
using System.Runtime.InteropServices;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEditorInternal;
using UnityEngine;

/// <summary>
/// Takes the Unity Editor screenshots used in the report (menu: Tools / Go-Kart / 3. Report screenshots, or create
/// Temp/report_capture.request while the editor is open). Walks through the steps below, enters Play mode
/// where needed and saves the main editor window as PNG (PrintWindow). Inspector changes made here are
/// temporary: the scenes are re-opened without saving. State survives the Play mode domain reload through SessionState.
/// Step 7 needs a trained network: it copies docs/week11/data/raw/weights_v2_rec3_s1.txt to TrainingData/weights_v2.txt.
/// </summary>
[InitializeOnLoad]
public static class ReportScreenshots
{
    private const string RequestFile = "Temp/report_capture.request";
    private const string DoneFile = "Temp/report_capture.done";
    private const string OutDir = "docs/week11/images/editor";
    private const string Weights = "docs/week11/data/raw/weights_v2_rec3_s1.txt";
    private const string StepKey = "GoKartShots.Step", TimeKey = "GoKartShots.T0", EnteredKey = "GoKartShots.Entered";

    // step: what to show                                                      Play   wait (s)
    //  1 Package Manager: Input System installed                                no     6
    //  2 CollectData scene, Kart selected, Drive in the Inspector               no     3
    //  3 Play: the teacher drives and Drive records (Scene view shows rays)     yes    20
    //  4 stop                                                                   no     2
    //  5 GoKartFinal, ANNKart selected, ANNDrive in the Inspector               no     3
    //  6 Play: training (MSE, alpha, progress on screen)                        yes    6
    //  7 stop, copy a trained weights file, Load From File on (not saved)       no     2
    //  8 Play: inference, the network drives                                    yes    25
    //  9 stop                                                                   no     2
    // 10 ANN self-check, Console                                                no     3
    // 11 re-open the scene without saving                                       no     1
    private static readonly float[] Wait = { 0f, 6f, 3f, 20f, 2f, 3f, 6f, 2f, 25f, 2f, 3f, 1f };
    private static bool IsPlayStep(int s) => s == 3 || s == 6 || s == 8;
    private static bool IsStopStep(int s) => s == 4 || s == 7 || s == 9;

    static ReportScreenshots()
    {
        EditorApplication.update += Tick;
    }

    [MenuItem("Tools/Go-Kart/3. Report screenshots")]
    public static void Begin()
    {
        Directory.CreateDirectory(OutDir);
        if (File.Exists(DoneFile)) File.Delete(DoneFile);
        SessionState.SetInt(StepKey, 1);
        SessionState.SetBool(EnteredKey, false);
    }

    private static double Now => EditorApplication.timeSinceStartup;

    private static void Tick()
    {
        if (File.Exists(RequestFile))
        {
            File.Delete(RequestFile);
            Begin();
        }
        int step = SessionState.GetInt(StepKey, 0);
        if (step == 0) return;
        if (step == 1 && EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorApplication.isPlaying = false;
            return;
        }
        if (!SessionState.GetBool(EnteredKey, false))
        {
            SessionState.SetBool(EnteredKey, true);
            SessionState.SetFloat(TimeKey, (float)Now);
            try { Enter(step); } catch (Exception e) { Fail(e); }
            return;
        }

        if ((IsPlayStep(step) && !EditorApplication.isPlaying) || (IsStopStep(step) && EditorApplication.isPlayingOrWillChangePlaymode)
            || EditorApplication.isCompiling)
        {
            SessionState.SetFloat(TimeKey, (float)Now);
            return;
        }
        InternalEditorUtility.RepaintAllViews(); // an editor behind other windows does not repaint on its own
        if (Now - SessionState.GetFloat(TimeKey, 0f) < Wait[step]) return;
        if (RestoreIfMinimized()) { SessionState.SetFloat(TimeKey, (float)Now - Wait[step] + 1.5f); return; } // let it repaint

        try { Leave(step); } catch (Exception e) { Fail(e); return; }
        int next = step + 1 < Wait.Length ? step + 1 : 0;
        SessionState.SetInt(StepKey, next);
        SessionState.SetBool(EnteredKey, false);
        if (next == 0)
        {
            File.WriteAllText(DoneFile, "ok");
            Debug.Log("GOKART: report screenshots saved to " + OutDir);
        }
    }

    private static void Enter(int step)
    {
        switch (step)
        {
            case 1:
                EditorApplication.ExecuteMenuItem("Window/Layouts/Default");
                UnityEditor.PackageManager.UI.Window.Open("com.unity.inputsystem");
                break;
            case 2:
                CloseWindow("UnityEditor.PackageManager.UI.PackageManagerWindow,UnityEditor");
                ClearConsole();
                EditorSceneManager.OpenScene(GoKartSceneBuilder.CollectScene, OpenSceneMode.Single);
                ShowOnly(GameObject.Find("Kart"), typeof(Transform), typeof(Drive));
                break;
            case 3:
                EditorApplication.ExecuteMenuItem("Window/Layouts/2 by 3");
                ClearConsole();
                SetComponent<Drive>(so => so.FindProperty("teacher").objectReferenceValue = UnityEngine.Object.FindAnyObjectByType<TeacherDriver>());
                Selection.activeGameObject = GameObject.Find("Kart");
                EditorApplication.isPlaying = true;
                break;
            case 5:
                EditorApplication.ExecuteMenuItem("Window/Layouts/Default");
                EditorSceneManager.OpenScene(GoKartSceneBuilder.FinalScene, OpenSceneMode.Single);
                ShowOnly(GameObject.Find("ANNKart"), typeof(Transform), typeof(ANNDrive));
                break;
            case 6:
            case 8:
                ClearConsole();
                FocusGameView();
                EditorApplication.isPlaying = true;
                break;
            case 4:
            case 7:
            case 9:
                EditorApplication.isPlaying = false;
                break;
            case 10:
                ClearConsole();
                AnnSelfCheck.Run();
                var console = Type.GetType("UnityEditor.ConsoleWindow,UnityEditor");
                if (console != null) EditorWindow.GetWindow(console, false, null, true);
                break;
        }
    }

    private static void Leave(int step)
    {
        switch (step)
        {
            case 1: Capture("01_package_manager_input_system.png"); break;
            case 2: Capture("02_collect_kart_drive.png"); break;
            case 3: Capture("03_play_collect_rays.png"); break;
            case 5: Capture("04_final_anndrive.png"); break;
            case 6: Capture("05_play_training.png"); break;
            case 7:
                Directory.CreateDirectory(KartSensors.DataDirectory);
                File.Copy(Weights, KartSensors.WeightsPath, true);
                SetComponent<ANNDrive>(so => so.FindProperty("loadFromFile").boolValue = true);
                EditorApplication.ExecuteMenuItem("Window/Layouts/2 by 3");
                break;
            case 8: Capture("06_play_inference.png"); break;
            case 9: EditorApplication.ExecuteMenuItem("Window/Layouts/Default"); break;
            case 10: Capture("07_selfcheck_console.png"); break;
            case 11:
                EditorSceneManager.OpenScene(GoKartSceneBuilder.FinalScene, OpenSceneMode.Single); // discards the temporary changes
                break;
        }
    }

    /// <summary>Changes a component in the open scene; the scene is never saved.</summary>
    private static void SetComponent<T>(Action<SerializedObject> change) where T : UnityEngine.Object
    {
        var c = UnityEngine.Object.FindAnyObjectByType<T>(FindObjectsInactive.Include);
        var so = new SerializedObject(c);
        change(so);
        so.ApplyModifiedPropertiesWithoutUndo();
    }

    private static void CloseWindow(string typeName)
    {
        var t = Type.GetType(typeName);
        if (t == null) return;
        foreach (var w in Resources.FindObjectsOfTypeAll(t)) ((EditorWindow)w).Close();
    }

    /// <summary>Selects an object and folds every component except the given ones, so they fit in the Inspector.</summary>
    private static void ShowOnly(GameObject go, params Type[] keep)
    {
        foreach (var c in go.GetComponents<Component>())
            InternalEditorUtility.SetIsInspectorExpanded(c, Array.IndexOf(keep, c.GetType()) >= 0);
        Selection.activeGameObject = go;
        ActiveEditorTracker.sharedTracker.ForceRebuild();
    }

    private static void FocusGameView()
    {
        var gameViewType = Type.GetType("UnityEditor.GameView,UnityEditor");
        if (gameViewType != null) EditorWindow.GetWindow(gameViewType, false, null, true);
    }

    private static void ClearConsole()
    {
        Type.GetType("UnityEditor.LogEntries,UnityEditor")?.GetMethod("Clear")?.Invoke(null, null);
    }

    [StructLayout(LayoutKind.Sequential)] private struct RECT { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)]
    private struct BITMAPINFOHEADER
    {
        public int biSize, biWidth, biHeight; public short biPlanes, biBitCount;
        public int biCompression, biSizeImage, biXPelsPerMeter, biYPelsPerMeter, biClrUsed, biClrImportant;
    }
    [DllImport("user32.dll")] private static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);
    private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] private static extern bool EnumWindows(EnumWindowsProc proc, IntPtr lParam);
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
    [DllImport("user32.dll")] private static extern bool IsWindowVisible(IntPtr hWnd);

    [DllImport("user32.dll")] private static extern bool IsIconic(IntPtr hWnd);
    [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr hWnd, int cmd);

    /// <summary>A minimized window cannot be captured: restore it without taking the focus (SW_SHOWNOACTIVATE).</summary>
    private static bool RestoreIfMinimized()
    {
        uint own = (uint)System.Diagnostics.Process.GetCurrentProcess().Id;
        bool restored = false;
        EnumWindows((h, _) =>
        {
            GetWindowThreadProcessId(h, out uint pid);
            if (pid == own && IsWindowVisible(h) && IsIconic(h)) { ShowWindow(h, 4); restored = true; }
            return true;
        }, IntPtr.Zero);
        return restored;
    }

    private static IntPtr LargestEditorWindow()
    {
        uint own = (uint)System.Diagnostics.Process.GetCurrentProcess().Id;
        IntPtr best = IntPtr.Zero;
        long bestArea = 0;
        EnumWindows((h, _) =>
        {
            GetWindowThreadProcessId(h, out uint pid);
            if (pid == own && IsWindowVisible(h) && GetWindowRect(h, out RECT r))
            {
                long area = (long)(r.Right - r.Left) * (r.Bottom - r.Top);
                if (area > bestArea) { bestArea = area; best = h; }
            }
            return true;
        }, IntPtr.Zero);
        return best;
    }
    [DllImport("user32.dll")] private static extern bool PrintWindow(IntPtr hWnd, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] private static extern IntPtr GetDC(IntPtr hWnd);
    [DllImport("user32.dll")] private static extern int ReleaseDC(IntPtr hWnd, IntPtr hdc);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateCompatibleDC(IntPtr hdc);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateCompatibleBitmap(IntPtr hdc, int w, int h);
    [DllImport("gdi32.dll")] private static extern IntPtr SelectObject(IntPtr hdc, IntPtr obj);
    [DllImport("gdi32.dll")] private static extern bool DeleteObject(IntPtr obj);
    [DllImport("gdi32.dll")] private static extern bool DeleteDC(IntPtr hdc);
    [DllImport("gdi32.dll")] private static extern int GetDIBits(IntPtr hdc, IntPtr bmp, uint start, uint lines, byte[] bits, ref BITMAPINFOHEADER info, uint usage);

    /// <summary>
    /// Copies the main editor window with PrintWindow, which also works while the window is behind other
    /// windows, so the screenshots never take the screen away from whoever is using the computer.
    /// </summary>
    private static void Capture(string file)
    {
        IntPtr hwnd = LargestEditorWindow(); // MainWindowHandle can briefly point to a small popup
        if (hwnd == IntPtr.Zero || !GetWindowRect(hwnd, out RECT r))
            throw new InvalidOperationException("Editor window not found; screenshot not taken: " + file);
        int w = r.Right - r.Left, h = r.Bottom - r.Top;
        IntPtr screen = GetDC(IntPtr.Zero), mem = CreateCompatibleDC(screen), bmp = CreateCompatibleBitmap(screen, w, h);
        IntPtr old = SelectObject(mem, bmp);
        try
        {
            if (!PrintWindow(hwnd, mem, 2)) // PW_RENDERFULLCONTENT
                throw new InvalidOperationException("PrintWindow failed: " + file);
            var info = new BITMAPINFOHEADER { biSize = Marshal.SizeOf<BITMAPINFOHEADER>(), biWidth = w, biHeight = h, biPlanes = 1, biBitCount = 32 };
            var bgra = new byte[w * h * 4];
            SelectObject(mem, old);
            GetDIBits(mem, bmp, 0, (uint)h, bgra, ref info, 0); // bottom-up rows, as Texture2D expects
            var rgba = new Color32[w * h];
            for (int i = 0; i < rgba.Length; i++)
                rgba[i] = new Color32(bgra[i * 4 + 2], bgra[i * 4 + 1], bgra[i * 4], 255);
            var tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
            tex.SetPixels32(rgba);
            tex.Apply();
            File.WriteAllBytes(Path.Combine(OutDir, file), tex.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(tex);
        }
        finally
        {
            DeleteObject(bmp);
            DeleteDC(mem);
            ReleaseDC(IntPtr.Zero, screen);
        }
        Debug.Log("GOKART: captured " + file);
    }

    private static void Fail(Exception e)
    {
        SessionState.SetInt(StepKey, 0);
        if (EditorApplication.isPlaying) EditorApplication.isPlaying = false;
        File.WriteAllText(DoneFile, "error: " + e);
        Debug.LogException(e);
    }
}
