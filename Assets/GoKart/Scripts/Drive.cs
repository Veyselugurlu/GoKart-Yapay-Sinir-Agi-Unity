using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Player controlled kart. W/S or Up/Down: forward/back, A/D or Left/Right: steer.
/// While driving, every fixed step the five sensor values and the pressed keys are appended to
/// TrainingData/trainingData_v2.csv (7 columns: F,R,L,FR,FL,throttle,steer).
/// </summary>
public class Drive : MonoBehaviour
{
    public float speed = 25.0f;
    public float rotationSpeed = 100.0f;
    public float visibleDistance = 50.0f;
    public bool recordTrainingData = true;
    public TerrainCollider terrain;

    [Tooltip("Optional. When set, this scripted driver presses the keys instead of the keyboard (repeatable data collection).")]
    public TeacherDriver teacher;

    [SerializeField] float translationInput;
    [SerializeField] float rotationInput;

    StreamWriter writer;
    public int RecordedRows { get; private set; }

    void Awake()
    {
        if (terrain == null) terrain = FindFirstObjectByType<TerrainCollider>();
    }

    void OnEnable()
    {
        if (!recordTrainingData) return;

        string path = KartSensors.TrainingDataPath;
        string header = KartSensors.DataHeader(visibleDistance, speed, rotationSpeed);
        Directory.CreateDirectory(Path.GetDirectoryName(path));

        bool existing = File.Exists(path) && new FileInfo(path).Length > 0;
        if (existing && File.ReadLines(path).First() != header)
        {
            // Written with other settings: keep it under another name and start a new file
            string archive = path + ".old-" + System.DateTime.Now.ToString("yyyyMMdd-HHmmss");
            File.Move(path, archive);
            Debug.LogWarning($"Training data had other settings, archived as {archive}");
            existing = false;
        }

        writer = new StreamWriter(path, true);
        writer.AutoFlush = true;
        if (!existing) writer.WriteLine(header);
        Debug.Log("Recording training data to " + path);
    }

    void OnDisable()
    {
        if (writer != null)
        {
            writer.Dispose();
            writer = null;
        }
    }

    void Update()
    {
        if (teacher != null) return;

        Keyboard k = Keyboard.current;
        translationInput = k == null ? 0 :
            ((k.wKey.isPressed || k.upArrowKey.isPressed) ? 1 : 0) -
            ((k.sKey.isPressed || k.downArrowKey.isPressed) ? 1 : 0);
        rotationInput = k == null ? 0 :
            ((k.dKey.isPressed || k.rightArrowKey.isPressed) ? 1 : 0) -
            ((k.aKey.isPressed || k.leftArrowKey.isPressed) ? 1 : 0);
    }

    void FixedUpdate()
    {
        bool record = true;
        if (teacher != null)
            record = teacher.Decide(transform, out translationInput, out rotationInput);

        // Sensors first, then the command of the same moment, then the move
        var inputs = KartSensors.Read(transform, terrain, visibleDistance);

        // Only "both keys released" is skipped: forward with no steering is a valid straight-driving example
        if (writer != null && record &&
            (translationInput != 0 || rotationInput != 0))
        {
            writer.WriteLine(
                string.Join(",", inputs.Select(KartSensors.Format)) + "," +
                KartSensors.Format(translationInput) + "," +
                KartSensors.Format(rotationInput));
            RecordedRows++;
        }

        KartSensors.Move(transform, translationInput, rotationInput, speed, rotationSpeed);
    }
}
