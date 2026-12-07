using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;

/// <summary>
/// Kart driven by a 5-10-2 network (tanh in both layers).
/// Load From File off: trains on TrainingData/trainingData_v2.csv and writes TrainingData/weights_v2.txt.
/// Load From File on: loads the weights and drives (inference only, the weights do not change).
/// </summary>
public class ANNDrive : MonoBehaviour
{
    ANN ann;
    public int epochs = 500, seed = 42;
    public bool loadFromFile = false;
    public bool driveAfterTraining = false;

    public float speed = 25.0f;
    public float rotationSpeed = 100.0f;
    public float visibleDistance = 50.0f;
    public TerrainCollider terrain;

    [Header("Experiment only")]
    [Tooltip("Earlier data handling: rounding, && filter, duplicate removal, [0,1] targets")]
    public bool legacyPipeline = false;
    [Tooltip("Control experiment: train only on rows where the driver was steering (what the && condition kept)")]
    public bool dropStraightRows = false;
    [Tooltip("Control experiment: the throttle the network chooses is multiplied by this (1 = unchanged)")]
    [Range(0, 1)] public float throttleScale = 1f;
    public bool showInfo = true;

    bool trainingDone = false;
    float trainingProgress = 0;
    double lastMSE = double.NaN, bestMSE = double.PositiveInfinity;
    string status = "Başlıyor";

    public float throttle, steer;  // last commands, visible in the Inspector

    public bool TrainingDone => trainingDone;
    public bool Failed { get; private set; }
    public double BestMSE => bestMSE;
    public int SampleCount { get; private set; }
    public string DatasetSummary { get; private set; }
    public event Action<int, double, double> EpochFinished;  // epoch, MSE, alpha
    public event Action TrainingFinished;

    struct Sample { public List<double> x, y; }

    string Header => KartSensors.WeightsHeader(visibleDistance, speed, rotationSpeed);

    void Start()
    {
        if (terrain == null) terrain = FindFirstObjectByType<TerrainCollider>();
        UnityEngine.Random.InitState(seed);  // same seed, same starting weights
        ann = new ANN(5, 2, 1, 10, 0.1);

        if (loadFromFile)
        {
            try
            {
                var lines = File.ReadAllLines(KartSensors.WeightsPath);
                if (lines.Length != 2 || lines[0] != Header)
                    throw new InvalidDataException("Incompatible weights/settings");
                ann.LoadWeights(lines[1]);
                trainingProgress = 1;
                trainingDone = true;
                status = "Ağırlıklar yüklendi, sürüyor";
            }
            catch (Exception e)
            {
                Fail("Weights could not be loaded from " + KartSensors.WeightsPath + ": " + e.Message);
            }
        }
        else StartCoroutine(LoadTrainingSet());
    }

    void OnGUI()
    {
        if (!showInfo || ann == null) return;
        GUI.Box(new Rect(15, 15, 330, 100), "");
        GUI.Label(new Rect(25, 20, 320, 22), "Durum: " + status);
        GUI.Label(new Rect(25, 40, 320, 22), "MSE: " + (double.IsNaN(lastMSE) ? "-" : lastMSE.ToString("0.00000", CultureInfo.InvariantCulture)) +
                                             "   en iyi: " + (double.IsInfinity(bestMSE) ? "-" : bestMSE.ToString("0.00000", CultureInfo.InvariantCulture)));
        GUI.Label(new Rect(25, 60, 320, 22), "Alpha: " + ann.alpha.ToString("0.#####", CultureInfo.InvariantCulture));
        GUI.Label(new Rect(25, 80, 320, 22), "İlerleme: %" + (trainingProgress * 100).ToString("0", CultureInfo.InvariantCulture));
    }

    void Fail(string message)
    {
        Failed = true;
        trainingDone = false;
        status = "Hata: Console'a bakın";
        Debug.LogError(message);
    }

    /// <summary>Reads the CSV once and checks it: header, 7 columns, numbers, ranges.</summary>
    List<Sample> ReadSamples()
    {
        string path = KartSensors.TrainingDataPath;
        if (!File.Exists(path)) throw new FileNotFoundException("No training data at " + path);

        string expected = KartSensors.DataHeader(visibleDistance, speed, rotationSpeed);
        var rows = new List<Sample>();
        int lineNo = 0;
        foreach (string line in File.ReadLines(path))
        {
            lineNo++;
            if (lineNo == 1)
            {
                if (line != expected) throw new InvalidDataException("Training data was recorded with other settings: " + line);
                continue;
            }
            if (string.IsNullOrWhiteSpace(line)) continue;
            string[] data = line.Split(',');
            if (data.Length != 7) throw new InvalidDataException($"Line {lineNo}: 7 columns expected, found {data.Length}");

            var v = new double[7];
            for (int i = 0; i < 7; i++)
                if (!double.TryParse(data[i], NumberStyles.Float, CultureInfo.InvariantCulture, out v[i]) || double.IsNaN(v[i]) || double.IsInfinity(v[i]))
                    throw new InvalidDataException($"Line {lineNo}: '{data[i]}' is not a number");
            for (int i = 0; i < 5; i++)
                if (v[i] < 0 || v[i] > 1) throw new InvalidDataException($"Line {lineNo}: sensor value {v[i]} outside [0,1]");
            if (Math.Abs(v[5]) > 1 || Math.Abs(v[6]) > 1) throw new InvalidDataException($"Line {lineNo}: command outside [-1,1]");
            if (v[5] == 0 && v[6] == 0) continue;  // nothing to learn

            rows.Add(new Sample { x = v.Take(5).ToList(), y = new List<double> { v[5], v[6] } });
        }

        int straight = rows.Count(r => r.y[1] == 0), left = rows.Count(r => r.y[1] < 0), right = rows.Count(r => r.y[1] > 0);
        DatasetSummary = $"{rows.Count} samples: straight {straight}, left {left}, right {right}";
        Debug.Log("Training data " + DatasetSummary);

        if (legacyPipeline)
        {
            rows = LegacyPipeline.Convert(rows.Select(r => (r.x, r.y)))
                                 .Select(r => new Sample { x = r.x, y = r.y }).ToList();
            Debug.Log($"Earlier data handling kept {rows.Count} rows");
        }
        if (dropStraightRows)
        {
            rows = rows.Where(r => r.y[1] != 0).ToList();
            Debug.Log($"Straight-driving rows removed, {rows.Count} rows left");
        }
        if (rows.Count == 0) throw new InvalidDataException("No usable rows in " + path);
        return rows;
    }

    IEnumerator LoadTrainingSet()
    {
        status = "Veri okunuyor";
        List<Sample> rows = null;
        try { rows = ReadSamples(); }
        catch (Exception e) { Fail(e.Message); yield break; }
        SampleCount = rows.Count;

        var rng = new System.Random(seed);
        int[] order = new int[rows.Count];
        for (int i = 0; i < order.Length; i++)
            order[i] = i;

        string best = ann.PrintWeights();
        bestMSE = double.PositiveInfinity;
        status = "Eğitiliyor";

        for (int e = 0; e < epochs; e++)
        {
            // Fisher-Yates: a new order every epoch, the same orders for the same seed
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
            for (int i = 0; i < order.Length; i++)
            {
                Sample row = rows[order[i]];
                ann.Train(row.x, row.y);
            }

            // Separate evaluation with the weights fixed: squared error over both outputs and all samples
            double sum = 0;
            foreach (Sample row in rows)
            {
                var prediction = ann.CalcOutput(row.x);
                sum += (row.y[0] - prediction[0]) * (row.y[0] - prediction[0]) +
                       (row.y[1] - prediction[1]) * (row.y[1] - prediction[1]);
            }
            double mse = sum / (2.0 * rows.Count);
            lastMSE = mse;

            // Adaptive learning: keep improvements and speed up a little, otherwise go back and slow down
            if (!double.IsNaN(mse) && !double.IsInfinity(mse) && mse < bestMSE)
            {
                bestMSE = mse;
                best = ann.PrintWeights();
                ann.alpha = Math.Min(0.2, ann.alpha * 1.01);
            }
            else
            {
                ann.LoadWeights(best);
                ann.alpha = Math.Max(0.001, ann.alpha * 0.5);
            }

            trainingProgress = (e + 1f) / epochs;
            EpochFinished?.Invoke(e + 1, mse, ann.alpha);
            yield return null;
        }

        ann.LoadWeights(best);
        Directory.CreateDirectory(Path.GetDirectoryName(KartSensors.WeightsPath));
        File.WriteAllLines(KartSensors.WeightsPath, new[] { Header, best });
        Debug.Log($"Training finished, best MSE {bestMSE:0.00000}, weights saved to {KartSensors.WeightsPath}");
        status = driveAfterTraining ? "Eğitim bitti, sürüyor" : "Eğitim bitti, ağırlıklar kaydedildi";
        trainingDone = driveAfterTraining;
        TrainingFinished?.Invoke();
    }

    void FixedUpdate()
    {
        if (!trainingDone) return;

        var inputs = KartSensors.Read(transform, terrain, visibleDistance);
        if (legacyPipeline) inputs = LegacyPipeline.Inputs(inputs);
        var outputs = ann.CalcOutput(inputs);   // prediction only, no training
        if (outputs.Count != 2 || outputs.Any(o => double.IsNaN(o) || double.IsInfinity(o)))
        {
            Fail("Network produced an invalid output");
            return;
        }

        double t = outputs[0], r = outputs[1];
        if (legacyPipeline) { t = LegacyPipeline.MapFrom01(t); r = LegacyPipeline.MapFrom01(r); }
        throttle = Mathf.Clamp((float)t, -1, 1) * throttleScale;
        steer = Mathf.Clamp((float)r, -1, 1);
        KartSensors.Move(transform, throttle, steer, speed, rotationSpeed);
    }
}
