using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

/// <summary>
/// Shared by Drive (data collection) and ANNDrive (inference): both read the sensors and move the kart
/// with exactly the same code, so training and driving see the same inputs.
/// </summary>
public static class KartSensors
{
    public const string Version = "v2";

    // Recordings live next to Assets (not inside it), so Unity does not import them
    public static string DataDirectory => Path.GetFullPath(Path.Combine(Application.dataPath, "..", "TrainingData"));

    // Experiments point these to their own files; null means the default file
    public static string TrainingDataOverride, WeightsOverride;
    public static string TrainingDataPath => TrainingDataOverride ?? Path.Combine(DataDirectory, "trainingData_v2.csv");
    public static string WeightsPath => WeightsOverride ?? Path.Combine(DataDirectory, "weights_v2.txt");

    // First line of the data file and of the weights file. A file written with other settings is rejected.
    public static string Settings(float range, float speed, float rotationSpeed) =>
        string.Format(CultureInfo.InvariantCulture, "range={0};speed={1};rotationSpeed={2};fixedDeltaTime={3:0.###}",
                      range, speed, rotationSpeed, Time.fixedDeltaTime);

    public static string DataHeader(float range, float speed, float rotationSpeed) =>
        $"#GoKartANN {Version};{Settings(range, speed, rotationSpeed)};columns=F,R,L,FR,FL,throttle,steer";

    public static string WeightsHeader(float range, float speed, float rotationSpeed) =>
        $"#GoKartANN {Version} weights;layout=5-10-2 tanh;{Settings(range, speed, rotationSpeed)}";

    /// <summary>
    /// Five rays from the kart: front, right, left, front-right, front-left.
    /// Each value is the closeness 1 - d/D of the track wall (0 when the ray hits nothing within D).
    /// Only the track's TerrainCollider is queried, so the other kart and the ground plane do not disturb the reading.
    /// </summary>
    public static List<double> Read(Transform kart, TerrainCollider terrain, float range, bool draw = true)
    {
        Vector3 f = kart.forward;
        Vector3 r = kart.right;
        Vector3[] dirs = {
            f, r, -r,
            (f + r).normalized,
            (f - r).normalized
        };

        var inputs = new List<double>(dirs.Length);
        foreach (Vector3 direction in dirs)
        {
            bool found = terrain.Raycast(new Ray(kart.position, direction), out RaycastHit hit, range);
            if (draw)
                Debug.DrawRay(kart.position, direction * (found ? hit.distance : range), found ? Color.green : Color.red);
            inputs.Add(found
                ? 1.0 - Mathf.Clamp01(hit.distance / range)
                : 0.0);
        }
        return inputs;
    }

    /// <summary>Transform based movement in FixedUpdate: same time step for recording and for driving.</summary>
    public static void Move(Transform kart, float translationInput, float rotationInput, float speed, float rotationSpeed)
    {
        kart.Translate(0, 0, translationInput * speed * Time.fixedDeltaTime);
        kart.Rotate(0, rotationInput * rotationSpeed * Time.fixedDeltaTime, 0);
    }

    /// <summary>Comma separated file: always '.' as the decimal mark, whatever the PC's language is.</summary>
    public static string Format(double value) => value.ToString("0.######", CultureInfo.InvariantCulture);
}
