package com.acme;

import java.util.Map;

public class LoginService {
    private final Map<String, String> users;

    public LoginService(Map<String, String> users) {
        this.users = users;
    }

    public boolean authenticate(String username, String password) {
        if (username == null || password == null) {
            return false;
        }
        String stored = users.get(username);
        return stored != null && stored.equals(password);
    }

    public void logout(String username) {
        // legacy: sessions are not tracked server-side
    }
}
