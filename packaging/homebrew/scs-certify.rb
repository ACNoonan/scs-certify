class ScsCertify < Formula
  desc "Certified Shortest Common Superstring solver (Open, Cyclic, DNA-RC, FMSI masks, --pack)"
  homepage "https://github.com/ACNoonan/scs-certify"
  url "https://github.com/ACNoonan/scs-certify/archive/refs/tags/v0.7.1.tar.gz"
  sha256 "8a98ed05edd8efa2fb7baaee200f5c36eb36e1ea90d40f1d1612aeb9f9304652"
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
