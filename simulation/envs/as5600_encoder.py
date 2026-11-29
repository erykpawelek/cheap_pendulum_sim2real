import numpy as np

# ---- AS5600 magnetic encoder constants ------------------------------------
BITS      = 12                      # Output resolution (4096 counts/rev)
LSB       = 2 * np.pi / 2**BITS     # One count in radians (~0.088 deg = 1.53 mrad)
# Output noise before the ADC. Datasheet typ. ~0.015 deg (slow filter) to ~0.043 deg
# (fast filter) RMS; the fast value is used here (~0.5 LSB). Verify against your datasheet.
NOISE_RMS = 0.5 * LSB


class AS5600Encoder:
    """
    Sensor model of the AS5600 absolute magnetic encoder on the pendulum axis.
    Turns the ideal MuJoCo angle into what the MCU would read: Gaussian noise,
    12-bit quantization and 0..2*pi wrap. Velocity is not measured by the chip:
    it is a finite difference of two consecutive readings, as on the real controller.
    """

    def __init__(self, dt, noise_rms=NOISE_RMS):
        # Control period between two reads [s] (e.g. 0.02 s)
        self.dt = dt
        self.noise_rms = noise_rms
        self.prev = 0.0

    def _sample(self, theta, rng):
        """Noisy, quantized, wrapped angle reading in radians."""
        counts = np.round((theta + rng.normal(0.0, self.noise_rms)) / LSB)
        return float(counts % 2**BITS * LSB)

    def reset(self, theta, rng):
        """First reading of an episode. No previous sample exists, so velocity is 0."""
        self.prev = self._sample(theta, rng)
        return self.prev, 0.0

    def read(self, theta, rng):
        """Returns (angle, velocity) for the current control step."""
        angle = self._sample(theta, rng)
        # Shortest signed difference, so the 2*pi wrap does not create a velocity spike
        d = (angle - self.prev + np.pi) % (2 * np.pi) - np.pi
        self.prev = angle
        return angle, float(d / self.dt)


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
    print(f"ok | LSB = {LSB*1e3:.3f} mrad | static vel std = {np.std(vels):.3f} rad/s")
