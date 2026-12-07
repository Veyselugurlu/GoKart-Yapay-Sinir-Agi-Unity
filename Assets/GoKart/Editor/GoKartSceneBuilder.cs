using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// Builds the two scenes from the course Starter scene (Starter itself is left unchanged):
///   CollectData: Kart active with Drive (keyboard), ANNKart inactive.
///   GoKartFinal: Kart inactive, ANNKart active with ANNDrive, the camera follows ANNKart.
/// </summary>
public static class GoKartSceneBuilder
{
    const string Starter = "Assets/Starter.unity";
    public const string CollectScene = "Assets/GoKart/Scenes/CollectData.unity";
    public const string FinalScene = "Assets/GoKart/Scenes/GoKartFinal.unity";
    const string BuildPath = "Builds/GoKartANN/GoKartANN.exe";

    [MenuItem("Tools/Go-Kart/1. Build CollectData and GoKartFinal scenes")]
    public static void BuildScenes()
    {
        Directory.CreateDirectory("Assets/GoKart/Scenes");
        if (!Mathf.Approximately(Time.fixedDeltaTime, 0.02f))
            Debug.LogWarning("Project Settings > Time > Fixed Timestep should be 0.02, it is " + Time.fixedDeltaTime);

        // CollectData
        EditorSceneManager.OpenScene(Starter);
        var (kart, annKart, camera, terrain) = Find();
        SetupKart(kart, terrain);
        kart.SetActive(true);
        annKart.SetActive(false);
        EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(), CollectScene, true);

        // GoKartFinal
        EditorSceneManager.OpenScene(Starter);
        (kart, annKart, camera, terrain) = Find();
        SetupKart(kart, terrain);
        var ann = annKart.GetComponent<ANNDrive>();
        if (ann == null) ann = annKart.AddComponent<ANNDrive>();
        ann.terrain = terrain;
        ann.loadFromFile = false;
        ann.driveAfterTraining = false;
        camera.transform.SetParent(annKart.transform, false);  // same offset as behind Kart
        kart.SetActive(false);
        annKart.SetActive(true);

        var exp = new GameObject("Experiment").AddComponent<GoKartExperiment>();
        exp.kart = kart;
        exp.annKart = annKart;
        exp.followCamera = camera;
        EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(), FinalScene, true);

        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(FinalScene, true), new EditorBuildSettingsScene(CollectScene, true) };
        AssetDatabase.SaveAssets();
        Debug.Log("GOKART_SCENES_BUILT");
    }

    static (GameObject kart, GameObject annKart, Camera camera, TerrainCollider terrain) Find()
    {
        GameObject kart = null, annKart = null;
        foreach (var root in EditorSceneManager.GetActiveScene().GetRootGameObjects())
        {
            if (root.name == "Kart") kart = root;
            if (root.name == "ANNKart") annKart = root;
        }
        var camera = kart.transform.Find("Main Camera").GetComponent<Camera>();
        return (kart, annKart, camera, Object.FindFirstObjectByType<TerrainCollider>());
    }

    static void SetupKart(GameObject kart, TerrainCollider terrain)
    {
        var drive = kart.GetComponent<Drive>();
        if (drive == null) drive = kart.AddComponent<Drive>();
        drive.terrain = terrain;
        drive.speed = 25;
        drive.rotationSpeed = 100;
        drive.visibleDistance = 50;
        drive.recordTrainingData = true;
        if (kart.GetComponent<TeacherDriver>() == null) kart.AddComponent<TeacherDriver>();  // used only when Drive.teacher is set
    }

    [MenuItem("Tools/Go-Kart/2. Windows build")]
    public static bool BuildPlayer()
    {
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { FinalScene },
            locationPathName = BuildPath,
            target = BuildTarget.StandaloneWindows64,
            options = BuildOptions.None
        });
        Debug.Log("GOKART_BUILD_RESULT " + report.summary.result);
        return report.summary.result == UnityEditor.Build.Reporting.BuildResult.Succeeded;
    }

    public static void BuildAllBatch()
    {
        int code = 0;
        try { BuildScenes(); if (!AnnSelfCheck.Run()) code = 1; if (!BuildPlayer()) code = 1; }
        catch (System.Exception e) { Debug.LogException(e); code = 1; }
        EditorApplication.Exit(code);
    }

    [MenuItem("Tools/Go-Kart/Export terrain heights (for tools/make_centerline.py)")]
    public static void ExportHeights()
    {
        EditorSceneManager.OpenScene(Starter);
        var td = Object.FindFirstObjectByType<Terrain>().terrainData;
        int r = td.heightmapResolution;
        var h = td.GetHeights(0, 0, r, r);
        var csv = new StringBuilder();
        for (int z = 0; z < r; z++)
            for (int x = 0; x < r; x++)
                csv.Append((h[z, x] * td.size.y).ToString("0.###", CultureInfo.InvariantCulture)).Append(x < r - 1 ? "," : "\n");
        Directory.CreateDirectory("TrainingData");
        File.WriteAllText("TrainingData/terrain_heights.csv", csv.ToString());
        Debug.Log("Terrain heights written to TrainingData/terrain_heights.csv");
    }
}
