class ScsCertify < Formula
  desc "Certified Shortest Common Superstring solver (Open, Cyclic, DNA-RC, FMSI masks)"
  homepage "https://github.com/ACNoonan/scs-certify"
  url "https://github.com/ACNoonan/scs-certify/archive/refs/tags/v0.6.0.tar.gz"
  sha256 "198d5955e2f223bc473d5dc865a84ba9d2880d97bd35c3fab716d26b1b21517f"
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
