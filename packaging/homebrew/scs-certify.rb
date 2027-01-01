class ScsCertify < Formula
  desc "Certified Shortest Common Superstring solver (Open, Cyclic, DNA-RC, FMSI masks, --pack)"
  homepage "https://github.com/ACNoonan/scs-certify"
  url "https://github.com/ACNoonan/scs-certify/archive/refs/tags/v0.7.0.tar.gz"
  sha256 "3abaf2d634e4c4ac4b931a338a3dd552fff3130a39ceb5b8dc250647575b5bad"
  license "MIT"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "."), "--bin", "scs-certify"
  end

  test do
    system "#{bin}/scs-certify", "--self-test"
    output = pipe_output("#{bin}/scs-certify --json", "GATTACA\nTACAGA\nAGATT\n")
    assert_match '"certified_optimal":true', output
    assert_match '"length":10', output
  end
end
