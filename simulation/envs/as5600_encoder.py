import numpy as np

# ---- AS5600 magnetic encoder constants ------------------------------------
BITS      = 12                      # Output resolution (4096 counts/rev)
LSB       = 2 * np.pi / 2**BITS     # One count in radians (~0.088 deg = 1.53 mrad)
# Output noise before the ADC. Datasheet typ. ~0.015 deg (slow filter) to ~0.043 deg
# (fast filter) RMS; the fast value is used here (~0.5 LSB). Verify against your datasheet.
NOISE_RMS = 0.5 * LSB


class AS5600Encoder:
    """
    Sensor model of an AS5600 absolute magnetic encoder (pendulum axis or motor shaft).
    Turns the ideal MuJoCo angle into what the MCU would read: Gaussian noise,
    12-bit quantization and 0..2*pi wrap. Velocity is not measured by the chip:
    it is a finite difference of two consecutive readings, as on the real controller.
    With multiturn=True the angle is accumulated over turns (not wrapped), as the MCU
    does for the arm; the chip itself still only reports 0..2*pi.
    """

    def __init__(self, dt, noise_rms=NOISE_RMS, multiturn=False):
        # Control period between two reads [s] (e.g. 0.02 s)
        self.dt = dt
        self.noise_rms = noise_rms
        self.multiturn = multiturn
        self.prev = 0.0   # last wrapped reading
        self.total = 0.0  # accumulated multi-turn angle

    def _counts(self, theta, rng):
        """Noisy, quantized raw count from A5600 register (not yet wrapped)."""
        return np.round((theta + rng.normal(0.0, self.noise_rms)) / LSB)

    def _sample(self, theta, rng):
        """Noisy, quantized, wrapped angle reading in radians. MuJoCo returns raw continous angle, the A5600 return only 0-2*pi wrapped angle."""
        return float(self._counts(theta, rng) % 2**BITS * LSB)

    def reset(self, theta, rng):
        """First reading of an episode. No previous sample exists, so velocity is 0."""
        counts = self._counts(theta, rng)
        self.prev = float(counts % 2**BITS * LSB)
        self.total = float(counts * LSB)
        return (self.total if self.multiturn else self.prev), 0.0

    def read(self, theta, rng):
        """Returns (angle, velocity) for the current control step."""
        angle = self._sample(theta, rng)
        # Shortest signed difference, so the 2*pi wrap does not create a velocity spike, assuming the diff is smaller than pi
        # The error is not accumulating over time because the 2 measuments occure with + - signs so in longer horrizon we have noise form 1st and last
        d = (angle - self.prev + np.pi) % (2 * np.pi) - np.pi
        self.prev = angle
        self.total += d
        return (self.total if self.multiturn else angle), float(d / self.dt)


# ---- Quick self-check ------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    enc = AS5600Encoder(dt=0.02)
    enc.reset(0.0, rng)
    # Static pendulum across the 0/2*pi seam: no wrap spike, noise-only velocity
    vels = [enc.read(-1e-4, rng)[1] for _ in range(2000)]
    assert max(abs(v) for v in vels) < 0.5, "wrap spike or excessive velocity noise"
    # Readings sit on the count grid
    a, _ = enc.read(1.0, rng)
    assert abs(a / LSB - round(a / LSB)) < 1e-9
    # Multi-turn: three full turns must accumulate, not wrap
    mt = AS5600Encoder(dt=0.02, multiturn=True)
    mt.reset(0.0, rng)
    for k in range(1, 601):
        a, _ = mt.read(k * 2 * np.pi * 3 / 600, rng)
    assert abs(a - 6 * np.pi) < 5 * NOISE_RMS, "multi-turn angle drifted or wrapped"
    print(f"ok | LSB = {LSB*1e3:.3f} mrad | static vel std = {np.std(vels):.3f} rad/s")
