using UnityEngine;

/// <summary>
/// Scripted driver used instead of the keyboard so that training data can be collected repeatably with a seed.
/// It presses the same discrete keys a player would (throttle 1, steer -1 / 0 / +1): it aims at a point a little
/// ahead on the centre line and steers only when that point is more than a few degrees to the side.
/// It also wanders slowly between the left and right side of the road, so the data is not one single line.
/// With recovery manoeuvres on, it now and then swerves for a moment (not recorded) and the steering back to the
/// road is recorded: examples of getting back from a bad position.
/// </summary>
public class TeacherDriver : MonoBehaviour
{
    public int seed = 1;
    public float lookAhead = 14f;
    public float deadbandDegrees = 3f;
    public float laneOffsetMax = 8f;
    public bool recoveryManoeuvres = false;
    public float recoveryInterval = 6f;
    public float swerveSeconds = 0.35f;

    public int Swerves { get; private set; }
    public LapTracker Tracker { get; private set; }

    System.Random rng;
    float laneOffset, laneTarget, nextLaneChange, swerveLeft, swerveDir, nextSwerve;

    float Uniform(float a, float b) => a + (float)rng.NextDouble() * (b - a);

    void Init()
    {
        rng = new System.Random(seed);
        Tracker = new LapTracker();
        nextSwerve = Time.fixedTime + Uniform(0.5f, 1.5f) * recoveryInterval;
    }

    /// <summary>Returns false while the step should not be recorded (during a deliberate swerve).</summary>
    public bool Decide(Transform kart, out float throttle, out float steer)
    {
        if (rng == null) Init();
        float t = Time.fixedTime, dt = Time.fixedDeltaTime;
        Tracker.Update(kart.position);
        throttle = 1;

        if (swerveLeft > 0)
        {
            swerveLeft -= dt;
            steer = swerveDir;
            return false;
        }
        if (recoveryManoeuvres && t >= nextSwerve)
        {
            swerveLeft = swerveSeconds * Uniform(0.6f, 1.4f);
            swerveDir = rng.NextDouble() < 0.5 ? -1 : 1;
            nextSwerve = t + swerveLeft + Uniform(0.5f, 1.5f) * recoveryInterval;
            Swerves++;
            steer = swerveDir;
            return false;
        }

        if (t >= nextLaneChange)
        {
            laneTarget = Uniform(-laneOffsetMax, laneOffsetMax);
            nextLaneChange = t + Uniform(4f, 10f);
        }
        laneOffset = Mathf.MoveTowards(laneOffset, laneTarget, 2f * dt);

        TrackPath path = TrackPath.Instance;
        Vector3 target = path.PointAt(path.cumulative[Tracker.Index] + lookAhead, out Vector3 tangent);
        target += new Vector3(tangent.z, 0, -tangent.x) * laneOffset;   // right-hand side of the driving direction

        Vector3 forward = kart.forward; forward.y = 0;
        Vector3 toTarget = target - kart.position; toTarget.y = 0;
        float error = Vector3.SignedAngle(forward, toTarget, Vector3.up);  // positive: target is to the right
        steer = error > deadbandDegrees ? 1 : error < -deadbandDegrees ? -1 : 0;
        return true;
    }
}
