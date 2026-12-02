import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { BrainCircuit, User, Lock, ArrowRight } from "lucide-react";
import { startDemoSession } from "../utils/demoSession";
import "./Login.css";

function Signup() {
  const navigate = useNavigate();

  const [name, setName] = useState("");
  const [userId, setUserId] = useState("");
  const [password, setPassword] = useState("");

  const handleSignup = (e) => {
    e.preventDefault();

    if (name.trim() && userId.trim() && password.trim()) {
      startDemoSession(userId);
      navigate("/dashboard");
    }
  };

  return (
    <div className="login-page">
      <div className="login-card">

        <div className="login-logo-icon">
          <BrainCircuit size={32} />
        </div>

        <h1 className="login-logo">NEURO-VISION</h1>

        <p className="login-subtitle">
          EEG-Based Intelligent Interaction System
        </p>

        <div className="login-divider"></div>

        <span className="demo-access-badge">DEMO ACCESS · DEMO MODE ONLY</span>

        <h2>Create Account</h2>

        <p className="login-description">
          Join us and explore intelligent assistive technology.
        </p>

        <p className="demo-access-note">
          Demo Mode is not real account security. No accounts, passwords, or personal
          details are persisted.
        </p>

        <form onSubmit={handleSignup}>

          <label>Full Name</label>
          <div className="login-input-box">
            <User size={18} />
            <input
              type="text"
              placeholder="Enter your full name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
            />
          </div>

          <label>User ID</label>
          <div className="login-input-box">
            <User size={18} />
            <input
              type="text"
              placeholder="Create your User ID"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              required
            />
          </div>

          <label>Password</label>
          <div className="login-input-box">
            <Lock size={18} />
            <input
              type="password"
              placeholder="Create your password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </div>

          <button className="login-button" type="submit">
            Create Account
            <ArrowRight size={18} />
          </button>

        </form>

        <p className="signup-text">
          Already registered?
          <Link to="/login"> Login</Link>
        </p>

        <p className="login-footer">
          Empowering interaction through brain signals
        </p>

      </div>
    </div>
  );
}

export default Signup;