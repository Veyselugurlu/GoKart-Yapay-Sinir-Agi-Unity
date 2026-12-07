using System.Collections;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

/// <summary>
/// Runs one experiment step in a standalone build of the GoKartFinal scene, then quits. Does nothing without -mode.
///   -mode collect  -seed 3 -recovery 1 -laps 3 -data d.csv -out collect.csv
///        Kart + Drive driven by the TeacherDriver records d.csv (fresh file).
///   -mode train    -seed 3 -data d.csv -weights w.txt -epochs 500 [-legacyData 1] [-legacyAnn 1] [-dropStraight 1] -out epochs.csv
///        ANNKart trains on d.csv, writes w.txt and the MSE of every epoch.
///   -mode test     -weights w.txt [-legacyData 1] [-throttleScale 0.5] [-startAt 0.25 -startOffset 10 -startYaw 30] -seconds 240 -laps 3 -out test.csv [-path path.csv]
///        A new session loads w.txt and drives (Load From File). Stops after the given laps, when the kart leaves
///        the road, when it makes no progress for 10 s, or at the time limit. -startAt places the kart on the centre
///        line (fraction of the lap); -startOffset moves it sideways (units, + is right) and -startYaw turns it (degrees).
///   -recordFrames dir -recordEvery 4 -recordCount 300    screenshots for the animation (any mode)
/// Every frame is exactly one fixed step (0.02 s of game time), so a run gives the same result on every PC.
/// </summary>
[DefaultExecutionOrder(-100)]
public class GoKartExperiment : MonoBehaviour
{
    public GameObject kart, annKart;
    public Camera followCamera;

    string mode, outPath;
    string[] a;

    void Awake()
    {
        a = System.Environment.GetCommandLineArgs();
        mode = Str("-mode");
        string frames = Str("-recordFrames");
        if (mode == null && frames == null) return;

        Time.captureDeltaTime = Time.fixedDeltaTime;
        Application.runInBackground = true;  // a windowed recording must not pause when the window loses focus
        outPath = Str("-out");
        if (Str("-data") != null) KartSensors.TrainingDataOverride = Path.GetFullPath(Str("-data"));
        if (Str("-weights") != null) KartSensors.WeightsOverride = Path.GetFullPath(Str("-weights"));
        ANN.legacyUpdate = Num("-legacyAnn", 0) > 0;

        if (frames != null) StartCoroutine(Record(frames, (int)Num("-recordEvery", 4), (int)Num("-recordCount", 300)));

        switch (mode)
        {
            case "collect": StartCoroutine(Collect()); break;
            case "train": StartCoroutine(Train()); break;
            case "test": StartCoroutine(Test()); break;
        }
    }

    // ------------------------------------------------------------------ collect
    IEnumerator Collect()
    {
        annKart.SetActive(false);
        if (File.Exists(KartSensors.TrainingDataPath)) File.Delete(KartSensors.TrainingDataPath);

        var drive = kart.GetComponent<Drive>();
        var teacher = kart.GetComponent<TeacherDriver>();
        drive.teacher = teacher;
        drive.recordTrainingData = true;
        teacher.seed = (int)Num("-seed", 1);
        teacher.recoveryManoeuvres = Num("-recovery", 0) > 0;
        Attach(kart);
        kart.SetActive(true);   // Drive.OnEnable opens the data file

        float laps = Num("-laps", 3);
        var terrain = Terrain.activeTerrain;
        int offRoadSteps = 0, steps = 0;
        while (teacher.Tracker == null || teacher.Tracker.Laps < laps)
        {
            yield return new WaitForFixedUpdate();
            steps++;
            if (!TrackPath.OnRoad(kart.transform.position, terrain)) offRoadSteps++;
            if (Time.time > 60f * laps * 3) break;   // safety net
        }
        kart.SetActive(false);  // closes the file

        Write("seed,recovery,laps,seconds,recorded_rows,swerves,off_road_steps\n" +
              $"{teacher.seed},{(teacher.recoveryManoeuvres ? 1 : 0)},{F(teacher.Tracker.Laps)},{F(Time.time)},{drive.RecordedRows},{teacher.Swerves},{offRoadSteps}\n");
        Application.Quit();
    }

    // ------------------------------------------------------------------ train
    IEnumerator Train()
    {
        kart.SetActive(false);
        var ann = annKart.GetComponent<ANNDrive>();
        ann.loadFromFile = false;
        ann.driveAfterTraining = false;
        ann.seed = (int)Num("-seed", 42);
        ann.epochs = (int)Num("-epochs", 500);
        ann.legacyPipeline = Num("-legacyData", 0) > 0;
        ann.dropStraightRows = Num("-dropStraight", 0) > 0;

        var csv = new StringBuilder("epoch,mse,alpha\n");
        ann.EpochFinished += (e, mse, alpha) => csv.Append($"{e},{mse.ToString("R", CultureInfo.InvariantCulture)},{alpha.ToString("R", CultureInfo.InvariantCulture)}\n");
        bool finished = false;
        ann.TrainingFinished += () => finished = true;
        annKart.SetActive(true);

        while (!finished && !ann.Failed) yield return null;
        Write(csv.ToString());
        if (ann.Failed) Debug.LogError("EXPERIMENT FAILED");
        Debug.Log($"EXPERIMENT train samples={ann.SampleCount} bestMSE={ann.BestMSE.ToString("R", CultureInfo.InvariantCulture)} {ann.DatasetSummary}");
        Application.Quit(ann.Failed ? 1 : 0);
    }

    // ------------------------------------------------------------------ test
    IEnumerator Test()
    {
        kart.SetActive(false);
        var ann = annKart.GetComponent<ANNDrive>();
        ann.loadFromFile = true;
        ann.legacyPipeline = Num("-legacyData", 0) > 0;
        ann.throttleScale = Num("-throttleScale", 1);

        if (Str("-startAt") != null)
        {
            var track = TrackPath.Instance;
            Vector3 p = track.PointAt(Num("-startAt", 0) * track.Length, out Vector3 tangent);
            p += new Vector3(tangent.z, 0, -tangent.x) * Num("-startOffset", 0);
            annKart.transform.SetPositionAndRotation(new Vector3(p.x, annKart.transform.position.y, p.z),
                                                     Quaternion.AngleAxis(Num("-startYaw", 0), Vector3.up) * Quaternion.LookRotation(tangent));
        }
        Attach(annKart);
        annKart.SetActive(true);

        float seconds = Num("-seconds", 240), laps = Num("-laps", 3);
        var terrain = Terrain.activeTerrain;
        var tracker = new LapTracker();
        var path = new StringBuilder("t,x,z,laps,throttle,steer\n");
        string pathOut = Str("-path");
        string end = "time_limit";
        float lastProgressTime = 0, lastProgress = 0, steerAbs = 0, throttleSum = 0;
        int steps = 0;

        yield return null;  // ANNDrive.Start loads the weights
        if (ann.Failed) { Write("result\nload_failed\n"); Application.Quit(1); yield break; }

        while (true)
        {
            yield return new WaitForFixedUpdate();
            Vector3 pos = annKart.transform.position;
            tracker.Update(pos);
            steps++;
            steerAbs += Mathf.Abs(ann.steer);
            throttleSum += ann.throttle;
            float t = Time.time;
            if (steps % 10 == 0)
                path.Append($"{F(t)},{F(pos.x)},{F(pos.z)},{F(tracker.Laps)},{F(ann.throttle)},{F(ann.steer)}\n");

            if (!TrackPath.OnRoad(pos, terrain)) { end = "off_road"; break; }
            if (tracker.Laps >= laps) { end = "laps_done"; break; }
            if (tracker.Distance > lastProgress + 5f) { lastProgress = tracker.Distance; lastProgressTime = t; }
            else if (t - lastProgressTime > 10f) { end = "no_progress"; break; }
            if (t >= seconds) break;
        }

        if (pathOut != null) File.WriteAllText(pathOut, path.ToString());
        Write("end,laps,seconds,mean_abs_steer,mean_throttle\n" +
              $"{end},{F(tracker.Laps)},{F(Time.time)},{F(steerAbs / steps)},{F(throttleSum / steps)}\n");
        Application.Quit();
    }

    // ------------------------------------------------------------------ helpers
    void Attach(GameObject target)
    {
        if (followCamera == null) return;
        followCamera.transform.SetParent(target.transform, false);
    }

    static IEnumerator Record(string dir, int every, int count)
    {
        Directory.CreateDirectory(dir);
        for (int saved = 0, frame = 0; saved < count; frame++)
        {
            yield return new WaitForEndOfFrame();
            if (frame % every != 0) continue;
            Texture2D shot = ScreenCapture.CaptureScreenshotAsTexture();
            File.WriteAllBytes(Path.Combine(dir, $"frame_{saved:0000}.png"), shot.EncodeToPNG());
            Destroy(shot);
            saved++;
        }
    }

    void Write(string text)
    {
        if (outPath == null) return;
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath)));
        File.WriteAllText(outPath, text);
    }

    static string F(float v) => v.ToString("0.####", CultureInfo.InvariantCulture);

    string Str(string name)
    {
        int i = System.Array.IndexOf(a, name);
        return i >= 0 && i + 1 < a.Length ? a[i + 1] : null;
    }

    float Num(string name, float fallback) =>
        float.TryParse(Str(name), NumberStyles.Float, CultureInfo.InvariantCulture, out float v) ? v : fallback;
}
